"""Cache frozen CLIP image embeddings and raw concept similarities (no fitting)."""
import argparse
import hashlib
import json
from pathlib import Path
import os

os.environ.setdefault('HF_HOME', str(Path('data/models/huggingface').resolve()))
os.environ.setdefault('TORCH_HOME', str(Path('data/models/torch').resolve()))

import numpy as np
from PIL import Image
import torch
import open_clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest_path = Path('data/processed/metashift/manifest.json')
    concept_path = Path('configs/concepts.json')
    manifest = json.loads(manifest_path.read_text())
    concepts = json.loads(concept_path.read_text())
    checkpoint = Path('data/models/ViT-B-32.pt')
    if not checkpoint.exists():
        raise FileNotFoundError('Download the fixed CLIP checkpoint first')
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af':
        raise ValueError('Fixed CLIP checkpoint SHA-256 mismatch')
    device = args.device
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained=str(checkpoint), device=device,
        precision='fp16' if device.startswith('cuda') else 'fp32')
    model.eval()
    tokenizer = open_clip.get_tokenizer('ViT-B-32')
    prompts = [concepts['prompt_template'].format(concept=c) for c in concepts['concepts']]
    out = Path('artifacts/features')
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(manifest_path.read_bytes()+concept_path.read_bytes()).hexdigest()
    chunks = out/f'chunks_{fingerprint[:16]}'
    chunks.mkdir(exist_ok=True)
    with torch.inference_mode():
        text = torch.cat([model.encode_text(tokenizer(prompts[i:i+16]).to(device), normalize=True).float().cpu()
                          for i in range(0, len(prompts), 16)]).numpy()
        features = []
        for start in range(0, len(manifest), args.batch_size):
            part = chunks/f'{start:06d}_{args.batch_size}.npy'
            if part.exists():
                embeddings = np.load(part)
            else:
                batch = []
                for record in manifest[start:start+args.batch_size]:
                    with Image.open(record['path']) as image:
                        batch.append(preprocess(image.convert('RGB')))
                images = torch.stack(batch).to(device)
                if device.startswith('cuda'):
                    images = images.half()
                embeddings = model.encode_image(images, normalize=True).float().cpu().numpy()
                np.save(part, embeddings)
            features.append(embeddings)
            if start % (args.batch_size*25) == 0:
                print(f'{start}/{len(manifest)} image embeddings', flush=True)
    visual = np.concatenate(features)
    np.savez_compressed(out/'metashift_clip.npz', image_ids=np.array([r['image_id'] for r in manifest]),
                        visual=visual, concepts=visual@text.T, text_embeddings=text)
    provenance = {'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  'concepts_sha256': hashlib.sha256(concept_path.read_bytes()).hexdigest(),
                  'checkpoint_sha256': checkpoint_hash,
                  'encoder': 'ViT-B-32', 'pretrained': 'openai', 'device': device,
                  'precision': 'fp16' if device.startswith('cuda') else 'fp32',
                  'images': len(manifest), 'concepts': len(prompts)}
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
