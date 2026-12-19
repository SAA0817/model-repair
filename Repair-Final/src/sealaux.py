"""Check secondary summaries against synthetic edge cases, then seal historical and diagnostic inputs."""
from shared import *
import csv,tempfile
from secondary import compare
from analysis import analyze,table
assert not (EV/'freeze.json').exists()
check(read(EV/'diagnostics.json')['hashes'])
check(read(EV/'synthetic.json')['hashes'])
# Create invented winners (including a policy that always keeps M0).
sp=np.array(['test_unseen']*8+['test_non_target']*2+['test_seen']*2)
env=np.repeat(['bed','car','other','wall'],[4,4,2,2])
y=np.tile([0,1],6)
a=np.broadcast_to(y,(10,2,12)).copy();a[:,:,0]=1
z=np.broadcast_to(a[:,0,None,None,:],(10,50,8,12)).copy()
w=np.full((10,50,8),-1,int);z[:,20:,2,0]=0;w[:,20:,2]=1
guess=dict(ref=np.eye(2)[a],scores=np.eye(2)[z],winner=w,split=sp,env=env,y=y,ids=np.arange(12),methods=np.array(methods))
with tempfile.TemporaryDirectory(dir=D/'qa') as temp:
    tmp=Path(temp);f=tmp/'dev.csv'
    table(f,[dict(seed=s,block=b,method=methods[m],selected=w[s,b,m],feedback_fixed=0,feedback_broken=0,dev_break_pct=0.0,dev_macro_gain_pp=0.0) for s,b,m in np.ndindex(w.shape)])
    result,_=analyze(guess,tmp,f);compare(tmp,f,tmp)
    assert all(abs(t['transfer_pp']-12.5)<1e-9 for t in result)
    with (tmp/'edits.csv').open() as h:
        z=[a for a in csv.DictReader(h) if a['policy']=='sparse' and a['q']=='2'][0]
        assert int(z['positive'])==300 and int(z['negative'])==0
hist=ROOT/'Model-Repair-Review'/'analysis'
checks=[EV/'diagnostics.json',D/'DIAGNOSTICS.md',SRC/'secondary.py',SRC/'sealaux.py',ROOT/'configs/concepts.json',ROOT/'scripts/cache_features.py',
        ROOT/'scripts/prepare_splits.py',ROOT/'docs/numerical-reproducibility.md',ROOT/'reports/2026-11-17-full-experimental-report.md',
        *[hist/k for k in ['summary.csv','development.csv','mixed_folds.csv','reproduce.py']]]
write(EV/'supplement.json',dict(utc=now(),hashes={**digest(checks),**read(EV/'diagnostics.json')['hashes']},synthetic_passed=True,test_predictions=0))
print('Descriptive checks verified on synthetic examples. Historical inputs preserved.')
