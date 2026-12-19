"""Download the original author's pinned WILDS mirror and verify SHA-256."""
import hashlib
import json
from pathlib import Path
import tarfile
import requests

REVISION = '9df26fc8b17c3e54650b0ee634ab2d7804c638f1'
URL = f'https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/{REVISION}/waterbirds_v1.0.tar.gz'
SHA256 = '395444bbd7ca02036173877d72f9e818031e577d44b79e0fda7794c5e0072cc4'


def main():
    root = Path('data/raw/waterbirds').resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root/'waterbirds_v1.0.tar.gz'
    if not archive.exists():
        partial = archive.with_suffix('.part')
        with requests.get(URL, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            digest = hashlib.sha256()
            size = 0
            with partial.open('wb') as output:
                for chunk in response.iter_content(1024*1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                    if size//(50*1024*1024) != (size-len(chunk))//(50*1024*1024):
                        print(f'Downloaded {size/1024**2:.0f} MiB', flush=True)
        if digest.hexdigest() != SHA256:
            raise ValueError('Archive SHA-256 mismatch')
        partial.replace(archive)
    digest = hashlib.sha256()
    with archive.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError('Archive SHA-256 mismatch')
    count = 0
    with tarfile.open(archive) as source:
        for member in source:
            destination = (root/member.name).resolve()
            if not destination.is_relative_to(root) or member.issym() or member.islnk():
                raise ValueError('Unsafe archive member')
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, destination.open('wb') as output:
                    for chunk in iter(lambda: incoming.read(1024*1024), b''):
                        output.write(chunk)
                count += 1
            else:
                raise ValueError('Unsupported archive entry')
    report = {'url': URL, 'revision': REVISION, 'sha256': SHA256,
              'archive_bytes': archive.stat().st_size, 'extracted_files': count}
    (root/'download_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
