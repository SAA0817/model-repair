"""Flag perceptually similar images for review, without silently merging them."""
import hashlib
import json
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from scipy.fft import dctn


def main():
    records = json.loads(Path('data/raw/metashift/images_manifest.json').read_text())
    hashes = []
    for record in records:
        with Image.open(record['path']) as image:
            pixels = np.asarray(image.convert('L').resize((32,32)), dtype=float)
        low = dctn(pixels, norm='ortho')[:8,:8].flatten()
        bits = low > np.median(low[1:])
        value = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        hashes.append(value)
    pairs = []
    for i, a in enumerate(hashes):
        for j in range(i):
            distance = (a ^ hashes[j]).bit_count()
            if distance <= 4:
                pairs.append({'image_a': records[i]['image_id'], 'image_b': records[j]['image_id'],
                              'phash_distance': distance, 'label_a': records[i]['label'],
                              'label_b': records[j]['label'],
                              'exact_pixels': records[i]['pixel_sha256'] == records[j]['pixel_sha256']})
    out = Path('artifacts/audits')
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs, columns=['image_a','image_b','phash_distance','label_a','label_b','exact_pixels']).to_csv(
        out/'near_duplicate_candidates.csv', index=False)
    print(f'{len(records)} images; {len(pairs)} candidate pairs; manual review required before final splits')


if __name__ == '__main__':
    main()
