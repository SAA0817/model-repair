from pathlib import Path
import hashlib
import sys
root=Path(__file__).resolve().parents[1]
seen=set()
for line in (root/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest,name=line.split("  ",1)
    path=(root/name).resolve()
    if name in seen or not path.is_relative_to(root) or not path.is_file():
        sys.exit(f"Unexpected or missing file: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        sys.exit(f"Digest mismatch: {name}")
    seen.add(name)
if not seen:
    sys.exit("Empty checksum list")
print("Verified",len(seen),"repository file digests.")
