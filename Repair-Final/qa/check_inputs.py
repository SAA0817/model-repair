"""Independent split and historical figure checks. Inspects metadata, never computes predictions."""
from pathlib import Path
import csv,hashlib,json,collections,itertools,statistics,time
D=Path(__file__).resolve().parents[1];base=D.parent
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def csvrows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
a=load(base/'data/processed/metashift/manifest.json')
assert len(a)==len(set(q['image_id'] for q in a))==len(set(q['pixel_sha256'] for q in a))==3888
orig=list(itertools.chain.from_iterable(r['duplicate_ids'] for r in a))
assert len(orig)==len(set(orig))==3895
assert all(q['label']==['cat','dog'][q['y']] for q in a)
counts=collections.Counter((q['environment'],q['label'],q['split']) for q in a)
for row in csvrows(base/'data/processed/metashift/split_counts.csv'):
    for key in row.keys()-{'environment','label'}:assert int(row[key])==counts[row['environment'],row['label'],key]
for q in a:
    if q['split'] not in ['train','test_unseen']:assert not {'bed','car'}&set(q['contexts'])
    if q['split']=='test_unseen':assert q['environment'] in {'bed','car'}
tr=sum(q['split']=='train' and q['environment'] in ['bed','car'] for q in a)
assert tr==237
hist=base/'Model-Repair-Review'/'analysis'
summary=csvrows(hist/'summary.csv');dev=csvrows(hist/'development.csv');mixed=csvrows(hist/'mixed_folds.csv')
assert len(summary)==10 and len(dev)==250 and len(mixed)==25000
for t in summary:
    f=lambda a:[q for q in a if (q['method'],q['q'])==(t['method'],t['q'])]
    sub=f(dev);mc=f(mixed)
    assert len(sub)==int(t['blocks']) and len(mc)==100*len(sub)
    assert int(t['repairs'])==sum(int(q['repair']) for q in sub)
    for g,k,rows in [('same_gain_pp','gain_pp',sub),('rotation_gain_pp','rotated_gain_pp',sub),('mixed_gain_pp','gain_pp',mc),
                     ('same_break_pct','break_pct',sub),('rotation_break_pct','rotated_break_pct',sub),('mixed_break_pct','break_pct',mc)]:
        val=statistics.mean(float(q[k]) for q in rows)
        assert abs(val-float(t[g]))<1e-10,(g,val,t[g])
log=load(D/'evidence/supplement.json')
for k,v in log['hashes'].items():assert h(base/k)==v,k
print('3895 source IDs in 3888 disjoint groups, 237 training rows assigned to bed/car, no held-out labels outside training and transfer, 60 historical means matched.')
