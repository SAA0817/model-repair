"""Independent unannotated material verification; never runs legacy verification code."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repairlab.verification import cli

if __name__ == '__main__':
    raise SystemExit(cli('alignment'))
