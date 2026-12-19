"""Recount decisions directly from saved scores without calling the fitting or analysis functions."""
import numpy as np
import csv, json, hashlib, itertools
from pathlib import Path
def rows(path):
    with path.open(encoding='utf-8') as h:return list(csv.DictReader(h))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-11)
def check_counts(data,folder):
    y=data['y']; env=data['env']; split=data['split']
    ref=data['ref'];mod=data['scores']
    before=(ref[...,1]>ref[...,0])==y
    after=(mod[...,1]>mod[...,0])==y
    labels=['dense','fixed','sparse','worst','visual','rand0','rand1','rand2']
    assert data['methods'].tolist()==labels
    mask={'seen':split=='test_seen','other':split=='test_non_target','bed':env=='bed','car':env=='car'}
    for g in ['bed','car']:
        for yid,title in enumerate(['cat','dog']):mask[g+'_'+title]=mask[g]&(y==yid)
    indices={k:np.flatnonzero(v) for k,v in mask.items()}
    listed=rows(folder/'raw_counts.csv')
    assert len(listed)==32000
    bank={}; gain=np.zeros((10,50,8,len(y)),dtype='int8')
    for x in listed:
        s=int(x['seed']);b=int(x['block']);m=labels.index(x['method']);g=x['group'];ix=indices[g]
        assert int(x['selected'])==data['winner'][s,b,m]
        a=before[s,int(m==4),ix];z=after[s,b,m,ix]
        if data['winner'][s,b,m]<0:assert np.array_equal(a,z)
        old=int(a.sum());total=int(z.sum())
        both=int((a&z).sum())
        fixes=total-both; damage=old-both
        assert (len(ix),old,fixes,damage,total)==tuple(int(x[k]) for k in ['n','initial_correct','fixed','broken','correct'])
        assert (s,b,m,g) not in bank
        bank[s,b,m,g]=(100*(total-old)/len(ix),100*damage/old,100*old/len(ix),100*total/len(ix))
        if g in ['bed','car','other','seen']:gain[s,b,m,ix]=z.astype(int)-a.astype(int)
    assert len(bank)==32000
    for entry in rows(folder/'baseline.csv'):
        s=int(entry['seed']);ix=indices[entry['group']];a=before[s,int(entry['representation']=='visual'),ix]
        assert int(entry['n'])==len(ix) and int(entry['correct'])==int(a.sum())
        eq(float(entry['accuracy_pct']),a.mean()*100)
    groupkeys=[g for g in indices if '_' in g]
    for filename in ['methods.csv','methods_by_seed.csv','random_replicas.csv']:
        for rec in rows(folder/filename):
            q=int(rec['q']);policy=rec.get('policy',rec.get('method'))
            which=[5,6,7] if policy=='random' else [labels.index(policy)]
            seeds=[int(rec['seed'])] if 'seed' in rec else range(10)
            keys=list(itertools.product(seeds,range(20) if q==1 else range(20,50),which))
            edit=sum(data['winner'][v]>=0 for v in keys)
            eq(edit/len(keys),float(rec['active']))
            if 'runs' in rec:assert int(rec['runs'])==len(keys) and int(rec['edits'])==edit
            for g in indices:
                for j,metric in enumerate(['_pp','_break_pct','_initial_pct','_final_pct']):
                    eq(float(rec[g+metric]),np.mean([bank[(*v,g)][j] for v in keys]))
            eq(float(rec['transfer_pp']),np.mean([bank[(*v,g)][0] for v in keys for g in ['bed','car']]))
            eq(float(rec['minimum_pp']),np.mean([min(bank[(*v,g)][3] for g in groupkeys)-min(bank[(*v,g)][2] for g in groupkeys) for v in keys]))
    # E1 also equals the difference of grand q means for this complete balanced design.
    A=gain[:,20:,2].mean(1)-gain[:,:20,2].mean(1)
    B=np.mean([gain[:,20:,2]-gain[:,20:,m] for m in [5,6,7]],axis=(0,2))
    X=np.stack([A,B])
    def pts(x):return np.array([50*(x[mask['bed']].mean()+x[mask['car']].mean()),100*x[mask['bed']].mean(),100*x[mask['car']].mean()])
    def triple(rec):return np.array([float(rec[k]) for k in ['transfer_pp','bed_pp','car_pp']])
    algs=['coverage','columns']
    seedrows=rows(folder/'primary_by_seed.csv')
    assert len(seedrows)==20
    for rec in seedrows:eq(triple(rec),pts(X[algs.index(rec['contrast']),int(rec['seed'])]))
    pairrows=rows(folder/'primary_by_pair.csv')
    assert len(pairrows)==12
    cs=['wall','window','ground','table']
    for rec in pairrows:
        ij=tuple(cs.index(k) for k in rec['pair'].split('+'))
        p=list(itertools.combinations(range(4),2)).index(ij)
        t=slice(20+5*p,25+5*p)
        pooled=gain[:,t,2].mean((0,1))
        comp=np.mean([gain[:,5*i:5*i+5,2].mean((0,1)) for i in ij],0) if rec['contrast']=='coverage' else gain[:,t,5:8].mean((0,1,2))
        eq(triple(rec),pts(pooled-comp))
    img=X.mean(1)
    rng=np.random.default_rng(2026121905)
    ans=np.zeros((2,10000))
    for g in ['bed','car']:
        values=img[:,indices[g]];n=values.shape[1]
        # Same random stream. Independently use per-image multiplicities and weighted means.
        draws=rng.choice(n,size=(10000,n),replace=True)
        mult=np.array([np.bincount(row,minlength=n) for row in draws],dtype=float)
        ans+=50*(values@mult.T)/n
    eq(ans,np.load(folder/'bootstrap.npy'))
    result=rows(folder/'primary.csv')
    assert len(result)==2
    for rec in result:
        k=algs.index(rec['contrast'])
        eq(triple(rec),pts(img[k]))
        eq([float(rec['lo_pp']),float(rec['hi_pp'])],np.quantile(ans[k],[.0125,.9875]))
    return dict(count_rows_verified=len(listed),aggregate_rows_verified=138,seed_contrasts=len(seedrows),pair_contrasts=len(pairrows),
                bootstrap_values_verified=ans.size,heldout_predictions_recomputed=False,verified=True)

def main():
    assert __debug__
    here=Path(__file__).resolve()
    base=here.parents[1];ev=base/'evidence';out=base/'results';file=base/'run/heldout.npz'
    get=lambda f:json.loads((ev/f).read_text(encoding='utf-8'))
    meta=get('analyzed.json')
    assert sha(file)==meta['source']==get('test_done.json')['hashes']['Repair-Final/run/heldout.npz']
    assert sha(here)==get('freeze.json')['hashes']['Repair-Final/src/audit_test.py']
    assert all(sha(out/k)==v for k,v in meta['files'].items())
    with np.load(file) as scores:data={k:scores[k] for k in scores.files}
    report=check_counts(data,out)
    with (ev/'audit_test.json').open('x',encoding='utf-8') as h:
        json.dump(dict(report,analyzed_sha=sha(ev/'analyzed.json')),h,indent=2)
    print(report)
if __name__=='__main__':main()
