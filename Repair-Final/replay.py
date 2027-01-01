"""Verify or regenerate all result tables from saved scores, without model inference."""
from pathlib import Path
import json, sys, tempfile, csv, hashlib
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'src'))
from analysis import analyze
from audit_test import check_counts
from secondary import compare
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def check_tables(a,b):
    with a.open(encoding='utf8',newline='') as x,b.open(encoding='utf8',newline='') as y:
        rows=0
        ia,ib=csv.reader(x),csv.reader(y)
        for p,q in zip(ia,ib,strict=True):
            assert len(p)==len(q)
            for m,n in zip(p,q):
                if m!=n:
                    try:np.testing.assert_allclose(float(m),float(n),rtol=0,atol=2e-10)
                    except Exception:raise ValueError((a,rows,m,n))
            rows+=1
        return rows-1
def main():
    if not __debug__:raise RuntimeError('Please run without -O')
    ev=D/'evidence'
    if (D/'SHA256SUMS.txt').exists():
        for text in (D/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,p=text.split('  ',1)
            target=(D/p).resolve()
            assert target.is_relative_to(D) and sha(target)==h,p
    elif (D.parent/'SHA256SUMS.txt').exists():
        root=D.parent
        for text in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,p=text.split('  ',1)
            if p.startswith('Repair-Final/'):
                target=(root/p).resolve()
                assert target.is_relative_to(root) and sha(target)==h,p
    frozen=load(ev/'freeze.json');done=load(ev/'test_done.json');analysis=load(ev/'analyzed.json')
    assert sha(ev/'freeze.json')==load(ev/'test_open.json')['freeze_sha256']
    assert sha(ev/'analyzed.json')==load(ev/'audit_test.json')['analyzed_sha']
    assert frozen['utc']<load(ev/'test_open.json')['utc']<done['utc']
    for p in [*sorted((D/'src').glob('*.py')),D/'PLAN.md',ev/'dev.csv',D/'run/heldout.npz',ev/'freeze.json',ev/'test_open.json']:
        key='Repair-Final/'+p.relative_to(D).as_posix()
        assert sha(p)=={**frozen['hashes'],**done['hashes']}[key],key
    for f,h in analysis['files'].items():assert sha(D/'results'/f)==h
    assert sha(D/'run/heldout.npz')==analysis['source']
    with np.load(D/'run/heldout.npz') as f:data={k:f[k] for k in f.files}
    assert len(data['ids'])==1422 and len(set(data['ids']))==1422
    checks=check_counts(data,D/'results')
    with tempfile.TemporaryDirectory() as temp:
        saved=Path(temp)
        primary,methods=analyze(data,saved,ev/'dev.csv')
        compare(saved,ev/'dev.csv',saved)
        count=0;files=0
        for folder in [D/'results',D/'diagnostics']:
            for file in sorted(folder.glob('*.csv')):
                count+=check_tables(saved/file.name,file);files+=1
        assert load(saved/'initial_stability.json')==load(D/'results/initial_stability.json')
        np.testing.assert_allclose(np.load(saved/'bootstrap.npy'),np.load(D/'results/bootstrap.npy'),rtol=0,atol=2e-10)
    print('OK',checks)
    print('Reproduced',files,'CSV tables with',count,'data rows, plus bootstrap and initial stability.')
    for r in primary:print(r['contrast'],r['transfer_pp'],r['lo_pp'],r['hi_pp'])
if __name__=='__main__':main()
