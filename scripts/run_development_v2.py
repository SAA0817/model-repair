"""Development-only entry point. Default: read-only preflight; no final-test scorer."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repairlab.development_v2 import preflight, run, validate_invocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/development_v2.json')
    parser.add_argument('--engineering-smoke', action='store_true',
                        help='Explicit engineering-only mode; requires matching smoke config')
    parser.add_argument('--execute-development', action='store_true',
                        help='Explicitly authorize development repair fitting (never initial training/test scoring)')
    parser.add_argument('--output', help='New, nonexistent directory below artifacts/development_v2')
    parser.add_argument('--max-candidates', type=int, help='Override maximum scored candidates, including M0')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.max_candidates is not None:
        config['max_candidates'] = args.max_candidates
    validate_invocation(config, args.engineering_smoke)
    data, audit = preflight(Path('.'), config)
    print(json.dumps(audit, indent=2))
    if not audit['all_feasible']:
        raise SystemExit('Incomplete seed: all ten conditions audited; no fitting authorized')
    if args.execute_development:
        output = run(Path('.'), config, data, audit, args.output, args.config,
                     engineering_smoke=args.engineering_smoke)
        print(f'Development-only output: {output}')
    else:
        print('PREFLIGHT ONLY: zero fits; no output directory created; no final-test predictions.')


if __name__ == '__main__':
    main()
