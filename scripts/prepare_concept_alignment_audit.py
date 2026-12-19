"""Prepare local human-only concept audit; default/preflight never exports or trains."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repairlab.concept_alignment import prepare, export_materials, Limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/concept_alignment_audit.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='Read-only validation (default)')
    mode.add_argument('--export', action='store_true', help='Explicitly create new blind materials')
    parser.add_argument('--output', help='New child directory of artifacts/concept_alignment')
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    limits = Limits(config['max_seconds'], config['max_bytes'], start)
    plan, audit = prepare(Path('.'), config, limits)
    print(json.dumps(audit, indent=2, allow_nan=False))
    if args.export:
        out = export_materials(Path('.'), config, plan, audit, limits, args.output, args.config)
        print(f'EXPORTED UNANNOTATED: {out}')
    else:
        print('PREFLIGHT ONLY: no output directory, no annotation, no training or test predictions.')


if __name__ == '__main__':
    main()
