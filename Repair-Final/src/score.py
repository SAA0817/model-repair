"""Freeze development artifacts, then make a single score file. Does not fit or select."""
from shared import *
import argparse, platform, contextlib, io
from pathlib import Path

def locked():
    design=read(EV/'design.json'); expected=read(EV/'verified.json')
    assert expected['decisions']==4000 and expected['seeds']==10 and not expected['prior_discrepancies']
    assert design['device']=='cpu' and torch.get_num_threads()==4 and torch.get_num_interop_threads()==1
    assert design['torch']==torch.__version__ and design['numpy']==np.__version__ and design['python']==sys.version
    assert design['backend']==torch.__config__.show() and torch.are_deterministic_algorithms_enabled()
    files=[EV/k for k in ['design.json','heads.json','training_lock.json','development_done.json','verified.json','synthetic.json']]
    files+=sorted(SRC.glob('*.py'))+[ROOT/'data/processed/metashift/split_counts.csv',ROOT/'data/processed/metashift/split_audit.json']
    assert all((SRC/k).exists() for k in ['score.py','analysis.py','audit_test.py','synthetic.py'])
    hashes=digest(files)
    for k,x in enumerate(files[:6]):
        d=read(x);h=d['sha'] if not k else d['hashes']
        check(h);hashes.update(h)
    for s in range(10):
        h=read(RUN/f's{s}'/'summary.json')['hashes'];check(h);hashes.update(h)
    assert len([k for k in hashes if k.startswith('Repair-Final/run/s') and '/b' in k and k.endswith('.npz')])==500
    return hashes

def load_selected():
    with np.load(RUN/'selected.npz') as data:
        assert data['methods'].tolist()==methods
        W,B,winner=data['w'],data['b'],data['winner']
        correct=data['dev_correct']
    assert W.shape==(10,50,8,2,512) and B.shape==(10,50,8,2) and winner.shape==(10,50,8)
    assert np.isfinite(W).all() and np.isfinite(B).all()
    return W,B,winner,correct

def get_scores(x,W,B):
    # Every row receives only the locked head selected for that seed/block/method.
    n=len(x['concepts'])
    z0=np.empty((10,2,n,2),np.float32)
    z=np.empty((10,50,8,n,2),np.float32)
    for s in range(10):
        init=initial(s)
        for k,r in enumerate(reps):
            z0[s,k]=dev.predict(init[r],x[r])
        for b in range(50):
            for m in range(8):
                r='visual' if m==4 else 'concepts'
                w=torch.tensor(W[s,b,m,:,:x[r].shape[1]])
                a=core.Head(w,torch.tensor(B[s,b,m]))
                z[s,b,m]=dev.predict(a,x[r])
    assert np.isfinite(z).all() and np.isfinite(z0).all()
    return z0,z

def sanity(z0,z,win):
    assert np.array_equal(z[:,:20,2],z[:,:20,3])
    for s in range(10):
        for b,m in zip(*np.where(win[s]==-1)):
            assert np.array_equal(z[s,b,m],z0[s,int(m==4)])

def freeze():
    assert not (EV/'freeze.json').exists() and not (EV/'test_open.json').exists()
    seal=locked()
    W,B,win,correct=load_selected()
    ids,e,y,sp,_,xs=loaddev()
    a,b=get_scores(xs,W,B);sanity(a,b,win)
    assert np.array_equal((b.argmax(-1)==y)[...,sp=='dev'],correct)
    for s in range(10):
        with np.load(RUN/f'head{s}.npz') as h:
            assert all(np.array_equal(a[s,i],h[r+'_logits']) for i,r in enumerate(reps))
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):np.show_config()
    check(seal)
    write(EV/'freeze.json',dict(utc=now(),hashes=seal,test_predictions=0,platform=platform.platform(),
        torch=torch.__version__,numpy=np.__version__,python=sys.version,blas=buf.getvalue(),torch_backend=torch.__config__.show(),
        deterministic=True,threads=4,interop_threads=1,device='CPU',precision='float32',dev_predictions_verified=int(correct.size),
        scope='Fixed-head extension only. One evaluation. No re-selection or damage filtering. All analyses as in PLAN.md.'))
    print('Sealed',len(seal),'files after checking all',correct.size,'selected development decisions by image. No final scores yet.')

def evaluate():
    assert not any(x.exists() for x in [EV/'test_open.json',EV/'test_done.json',RUN/'heldout.npz'])
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
    plan=read(EV/'freeze.json')
    assert plan['hashes']==locked()
    check(plan['hashes'])
    W,B,win,_=load_selected()
    # No access to test features for inference until the exclusive marker is written.
    write(EV/'test_open.json',dict(utc=now(),freeze_sha256=sha(EV/'freeze.json'),mode='One evaluation of all locked policies on held-out images.'))
    start=time.perf_counter()
    records=read(ROOT/dev.INPUTS[0])
    rows=[i for sp in dev.TEST_SPLITS for i,r in enumerate(records) if r['split']==sp]
    rec=[records[i] for i in rows]
    ids=np.array([str(t['image_id']) for t in rec])
    truth=np.array([t['y'] for t in rec],int)
    env=np.array([t['environment'] for t in rec]);spl=np.array([t['split'] for t in rec])
    assert len(set(ids))==len(rec)==1422 and [(spl==s).sum() for s in dev.TEST_SPLITS]==[197,359,866]
    assert [(env==e).sum() for e in ('bed','car','other')]==[183,176,866]
    assert np.array_equal(spl=='test_unseen',np.isin(env,['bed','car']))
    with np.load(RUN/'safe.npz') as train,np.load(ROOT/dev.INPUTS[1]) as cache:
        assert cache['image_ids'].tolist()==[x['image_id'] for x in records]
        assert not set(ids)&set(train['ids'])
        x={r:torch.tensor((cache[r][rows]-train[r+'_mu'])/train[r+'_sd']) for r in reps}
        assert all(t.dtype==torch.float32 and t.device.type=='cpu' and torch.isfinite(t).all() for t in x.values())
    base,scores=get_scores(x,W,B)
    sanity(base,scores,win)
    np.savez_compressed(RUN/'heldout.npz',ids=ids,y=truth,env=env,split=spl,ref=base,scores=scores,winner=win,methods=methods)
    check(plan['hashes'])
    write(EV/'test_done.json',dict(utc=now(),seconds=time.perf_counter()-start,unique_images=len(ids),
          model_decisions=4000,baselines=20,hashes=digest([EV/'test_open.json',EV/'freeze.json',RUN/'heldout.npz'])))
    print('Locked scores saved for',len(ids),'unique images and 4000 decisions.')

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['freeze','evaluate'])
    a=parser.parse_args()
    (freeze if a.phase=='freeze' else evaluate)()
