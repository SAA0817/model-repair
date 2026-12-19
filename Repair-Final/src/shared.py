from pathlib import Path
import numpy as np, torch, json, hashlib, sys, time, itertools, datetime, os
D=Path(__file__).resolve().parents[1]; ROOT=D.parent
sys.path.insert(0,str(ROOT))
from repairlab import core,development_v2 as dev
RUN=D/'run'; EV=D/'evidence'; SRC=D/'src'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):
    with p.open('x',encoding='utf-8') as h:json.dump(x,h,indent=2,allow_nan=False)
def sha(p):return dev.sha256(p)
def digest(paths):return {str(p.relative_to(ROOT).as_posix()):sha(p) for p in paths}
def check(h):
    for key,value in h.items():
        if sha(ROOT/key)!=value:raise RuntimeError('Lock mismatch '+key)
cfg=read(ROOT/'configs/development_v2.json')
conds=dev.all_conditions(cfg); draws=cfg['draw_seeds']
assert draws==list(range(20261115,20261120)) and len(conds)==10
assert cfg['alpha']==[0,.25,.5,1] and cfg['preservation']==[.1,1,10] and cfg['steps']==160 and cfg['budget']==4
methods=['dense','fixed','sparse','worst','visual','rand0','rand1','rand2']
reps=['concepts','visual']
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def loaddev():
    meta=read(ROOT/dev.INPUTS[0]); prov=read(ROOT/dev.INPUTS[2])
    assert sha(ROOT/dev.INPUTS[0])==prov['manifest_sha256'] and sha(ROOT/'configs/concepts.json')==prov['concepts_sha256']
    with np.load(ROOT/dev.INPUTS[1]) as c:
        assert c['image_ids'].tolist()==[r['image_id'] for r in meta]
        rec,z,info=dev.isolate(meta,{k:c[k] for k in reps})
    assert info['excluded_rows']==1422 and len(rec)==2466
    ids=np.array([str(r['image_id']) for r in rec])
    e=np.array([r['environment'] for r in rec]); y=np.array([r['y'] for r in rec],int); sp=np.array([r['split'] for r in rec])
    assert not any(set(r.get('contexts',[]))&{'bed','car'} for r in rec if r['split']!='train')
    assert [(sp==k).sum() for k in dev.ALLOWED]==[1551,551,182,182]
    norm={};xs={}
    for k in reps:
        tr=z[k][sp=='train'];mu=tr.mean(0);sd=tr.std(0).clip(1e-6)
        norm[k+'_mu']=mu;norm[k+'_sd']=sd
        xs[k]=torch.tensor((z[k]-mu)/sd)
        assert xs[k].dtype==torch.float32 and torch.isfinite(xs[k]).all()
    return ids,e,y,sp,norm,xs
def initial(s):
    with np.load(RUN/f'head{s}.npz') as a:
        return {r:core.Head(torch.tensor(a[r+'_w']),torch.tensor(a[r+'_b'])) for r in reps}
def randomseed(m,c,d):return 2026121900+1000*(m-5)+10*c+d

