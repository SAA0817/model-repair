"""Synthetic checks before freezing. Does not read the image cache."""
from analysis import analyze, names
from audit_test import check_counts
from shared import D, EV, SRC, digest, now, write
import tempfile
import numpy as np
assert __debug__ and not (EV/'freeze.json').exists()
env=np.array(['bed']*5+['car']*4+['wall']*3+['other']*4)
y=np.array([0,0,1,1,1,0,0,1,1,1,0,1,1,0,0,1])
n=len(y)
spl=np.array(['test_unseen']*9+['test_seen']*3+['test_non_target']*4)
pred=y.copy();pred[[0,5]]=1
baseline=np.broadcast_to(pred,(10,2,n)).copy()
by=np.broadcast_to(pred,(10,50,8,n)).copy()
win=np.full((10,50,8),-1,dtype=int)
by[:,:20,2:4,5]=0;win[:,:20,2:4]=1
by[:,20:,2,0]=0;win[:,20:,2]=3
by[:,20:,2,12]=0
by[:,20:,5,0]=0;win[:,20:,5]=2
by[3,26,1,2]=0;win[3,26,1]=2
by[4,18,4,6]=1;win[4,18,4]=1
scores=lambda v:np.eye(2,dtype=np.float32)[v]
d=dict(y=y,env=env,split=spl,ids=np.arange(n),ref=scores(baseline),scores=scores(by),winner=win,methods=np.array(names))
with tempfile.TemporaryDirectory(dir=D/'qa') as folder:
    from pathlib import Path
    r,g=analyze(d,Path(folder))
    np.testing.assert_allclose([x['transfer_pp'] for x in r],[-2.5,20/3])
    q2=next(v for v in g if v['policy']=='sparse' and v['q']==2)
    np.testing.assert_allclose([q2[k] for k in ['transfer_pp','other_pp','other_break_pct','minimum_pp']],[10,-25,25,0])
    checked=check_counts(d,Path(folder))
print('Synthetic tests passed',checked)
write(EV/'synthetic.json',dict(utc=now(),hashes=digest([SRC/k for k in ['score.py','analysis.py','synthetic.py','audit_test.py']]),tested=checked,
     example_primary_pp=[r[0]['transfer_pp'],r[1]['transfer_pp']],real_images=0))
