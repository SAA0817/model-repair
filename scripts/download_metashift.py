"""Download only cat/dog images from the official GQA ZIP using HTTP ranges.

No full 21.8 GB ZIP is stored. ZIP CRC and Pillow decoding are checked for every image.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import struct
import threading
import time
import zipfile
import zlib

from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from inspect_metadata import load_metadata

URL = 'https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip'
METADATA_URL = 'https://raw.githubusercontent.com/Weixin-Liang/MetaShift/main/dataset/meta_data/full-candidate-subsets.pkl'
METADATA_SHA256 = 'aad22310fe65024573175216c7da18d4b69ab6da28afa10e9e5b1714650ee1e4'
ROOT = Path('data/raw/metashift')
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        LOCAL.session.mount('https://', HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    return LOCAL.session


def get_range(start, end):
    # Distinct query keys avoid intermediary caching of failures for unrelated ranges.
    response = session().get(URL+f'?range={start}-{end}', headers={'Range': f'bytes={start}-{end}',
                                          'Accept-Encoding': 'identity'}, timeout=(15, 60), stream=True)
    with response:
        if response.status_code != 206:
            raise RuntimeError(f'Range request returned {response.status_code}; refusing full download')
        if not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
            raise RuntimeError('Unexpected Content-Range')
        content = response.content
        if len(content) != end-start+1:
            raise RuntimeError('Truncated range')
        return content


class RemoteZip(io.RawIOBase):
    def __init__(self):
        r = session().get(URL, headers={'Range': 'bytes=0-0'}, timeout=(15, 30))
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError('Server must support Range')
        self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.position = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size)+offset
        return self.position

    def tell(self):
        return self.position

    def read(self, n=-1):
        n = self.size-self.position if n < 0 else min(n, self.size-self.position)
        if n <= 0:
            return b''
        result = get_range(self.position, self.position+n-1)
        self.position += n
        return result


def image_record(image_id, path, content):
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        pixels = image.convert('RGB')
        pixel_hash = hashlib.sha256(str(pixels.size).encode()+pixels.tobytes()).hexdigest()
        width, height = image.size
    return {'image_id': image_id, 'path': path.as_posix(),
            'sha256': hashlib.sha256(content).hexdigest(), 'pixel_sha256': pixel_hash,
            'width': width, 'height': height, 'bytes': len(content)}


def fetch_image(image_id, info, archive_size):
    for attempt in range(3):
        try:
            return fetch_image_once(image_id, info, archive_size)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt+1)


def fetch_image_once(image_id, info, archive_size):
    path = ROOT/'images'/f'{image_id}.jpg'
    if path.exists():
        content = path.read_bytes()
        if len(content) == info['size'] and zlib.crc32(content) == info['crc']:
            return image_record(image_id, path, content)
        raise ValueError(f'Existing image CRC mismatch: {image_id}')
    # GQA uses original Visual Genome images. Prefer the official single-image
    # host, and require byte-size + ZIP CRC equality with the GQA archive.
    if image_id.isdigit():
        for folder in ['VG_100K', 'VG_100K_2']:
            url = f'https://cs.stanford.edu/people/rak248/{folder}/{image_id}.jpg'
            response = session().get(url, timeout=(10, 30))
            if response.status_code == 200:
                content = response.content
                if len(content) == info['size'] and zlib.crc32(content) == info['crc']:
                    record = image_record(image_id, path, content)
                    temporary = path.with_suffix('.part')
                    temporary.write_bytes(content)
                    temporary.replace(path)
                    return record
    # Local header extra field is at most 65535 bytes; one request per image.
    end = min(archive_size-1, info['offset']+30+len(info['name'].encode())+65535+info['compressed']-1)
    block = get_range(info['offset'], end)
    header = struct.unpack('<4s5H3I2H', block[:30])
    if header[0] != b'PK\x03\x04':
        raise ValueError('Invalid local ZIP header')
    begin = 30+header[-2]+header[-1]
    compressed = block[begin:begin+info['compressed']]
    if info['method'] == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(compressed, -15)
    elif info['method'] == zipfile.ZIP_STORED:
        content = compressed
    else:
        raise ValueError('Unsupported ZIP compression')
    if len(content) != info['size'] or zlib.crc32(content) != info['crc']:
        raise ValueError(f'ZIP integrity failure: {image_id}')
    record = image_record(image_id, path, content)
    temporary = path.with_suffix('.part')
    temporary.write_bytes(content)
    temporary.replace(path)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'images').mkdir(exist_ok=True)
    metadata_path = ROOT/'full-candidate-subsets.pkl'
    if not metadata_path.exists():
        response = session().get(METADATA_URL, timeout=(15,60))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != METADATA_SHA256:
            raise ValueError('Official metadata changed; review before using a new version')
        metadata_path.write_bytes(response.content)
    if hashlib.sha256(metadata_path.read_bytes()).hexdigest() != METADATA_SHA256:
        raise ValueError('Metadata SHA-256 mismatch')
    metadata = load_metadata(ROOT/'full-candidate-subsets.pkl')
    ids_by_class = {label: set().union(*(ids for key, ids in metadata.items()
                                       if key.startswith(label+'('))) for label in ['cat', 'dog']}
    ambiguous = ids_by_class['cat'] & ids_by_class['dog']
    wanted = (ids_by_class['cat'] | ids_by_class['dog'])-ambiguous
    index_path = ROOT/'gqa_zip_index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        remote = RemoteZip()
        with zipfile.ZipFile(remote) as archive:
            entries = {Path(i.filename).stem: {'name': i.filename, 'offset': i.header_offset,
                       'compressed': i.compress_size, 'size': i.file_size, 'crc': i.CRC,
                       'method': i.compress_type} for i in archive.infolist()
                       if Path(i.filename).stem in wanted and i.filename.lower().endswith('.jpg')}
        index = {'url': URL, 'archive_size': remote.size, 'entries': entries}
        index_path.write_text(json.dumps(index), encoding='utf-8')
    missing = wanted-set(index['entries'])
    if missing:
        raise ValueError(f'{len(missing)} metadata IDs absent from archive')
    print(f'Downloading/verifying {len(wanted)} cat/dog images; excluded {len(ambiguous)} ambiguous IDs', flush=True)
    records, errors = [], []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_image, image_id, index['entries'][image_id], index['archive_size']): image_id
                   for image_id in sorted(wanted)}
        for count, future in enumerate(as_completed(futures), 1):
            image_id = futures[future]
            try:
                record = future.result()
                label = 'cat' if image_id in ids_by_class['cat'] else 'dog'
                record.update(label=label, contexts=sorted(k[len(label)+1:-1] for k, ids in metadata.items()
                                                         if k.startswith(label+'(') and image_id in ids))
                records.append(record)
            except Exception as error:
                errors.append({'image_id': image_id, 'error': str(error)})
                print(f'Failed {image_id}: {error}', flush=True)
            if count % 100 == 0 or count == len(wanted):
                print(f'{count}/{len(wanted)} processed; failures={len(errors)}', flush=True)
    records.sort(key=lambda r: r['image_id'])
    (ROOT/'images_manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    provenance = {'url': URL, 'equivalent_image_sources': ['https://cs.stanford.edu/people/rak248/VG_100K/',
                  'https://cs.stanford.edu/people/rak248/VG_100K_2/'],
                  'integrity': 'Every image matched original GQA ZIP size and CRC; SHA-256 and decoded-pixel SHA-256 recorded',
                  'metadata_sha256': hashlib.sha256((ROOT/'full-candidate-subsets.pkl').read_bytes()).hexdigest(),
                  'wanted': len(wanted), 'verified': len(records), 'ambiguous_excluded': len(ambiguous),
                  'bytes_on_disk': sum(r['bytes'] for r in records), 'errors': errors}
    (ROOT/'download_report.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2), flush=True)
    if errors:
        raise SystemExit('Some images failed; rerun to resume')


if __name__ == '__main__':
    main()
