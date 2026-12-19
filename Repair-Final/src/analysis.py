"""Analysis of locked, saved scores. NumPy only. No model code or optimization."""
import os, hashlib, json, csv, itertools
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]
RUN=D/'run';EV=D/'evidence'
names=['dense','fixed','sparse','worst','visual','rand0','rand1','rand2']
contexts=['wall','window','ground','table']
pairs=list(itertools.combinations(range(4),2))
conditions=[(v,) for v in contexts]+[(contexts[i],contexts[j]) for i,j in pairs]
policies={**{k:[i] for i,k in enumerate(names[:5])},'random':[5,6,7]}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path):
    with np.load(path) as f:return {k:f[k] for k in f.files}
def table(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]));out.writeheader();out.writerows(rows)
def write(p,x):
    with p.open('x',encoding='utf-8') as h:json.dump(x,h,indent=2,allow_nan=False)
def primary(diff,env):
    # s x 6 (pair) x 5 (draw) x image. Each constituent singleton is used 3 times.
    q1=diff[:,:20,2].reshape(len(diff),4,5,-1)
    q2=diff[:,20:,2].reshape(len(diff),6,5,-1)
    matched=np.stack([.5*(q1[:,i]+q1[:,j]) for i,j in pairs],axis=1)
    random=diff[:,20:,5:].mean(2).reshape(q2.shape)
    components=np.stack([q2-matched,q2-random],axis=0)
    eff=components.mean((1,2,3))
    u=env=='bed';v=env=='car'
    means=lambda x:np.stack((x[...,u].mean(-1)*100,x[...,v].mean(-1)*100,(x[...,u].mean(-1)+x[...,v].mean(-1))*50),axis=-1)
    packed=means(components)
    point=means(eff)
    assert np.allclose(packed.mean((1,2,3)),point,rtol=0,atol=1e-12)
    rng=np.random.Generator(np.random.PCG64(2026121905))
    # Shared sample for both contrasts. Draw the whole bed matrix, then the car matrix.
    boot=np.zeros((2,10000))
    for mask in [u,v]:
        ix=rng.integers(int(mask.sum()),size=(10000,int(mask.sum())))
        boot+=eff[:,mask][:,ix].mean(-1)*50
    limits=np.percentile(boot,[1.25,98.75],axis=1).T
    result=[];per_seed=[];by_pair=[];influence=[]
    for k,label in enumerate(['coverage','columns']):
        bed,car,gain=point[k];lo,hi=limits[k]
        result.append(dict(contrast=label,transfer_pp=gain,lo_pp=lo,hi_pp=hi,bed_pp=bed,car_pp=car,
            nonzero_bed=int(np.sum(np.abs(eff[k,u])>1e-12)),nonzero_car=int(np.sum(np.abs(eff[k,v])>1e-12))))
        for s,(b,c,g) in enumerate(packed[k].mean((1,2))):
            per_seed.append(dict(contrast=label,seed=s,transfer_pp=g,bed_pp=b,car_pp=c))
        for (i,j),(b,c,g) in zip(pairs,packed[k].mean((0,2))):
            by_pair.append(dict(contrast=label,pair=contexts[i]+'+'+contexts[j],transfer_pp=g,bed_pp=b,car_pp=c))
        for t in np.flatnonzero(u|v):
            influence.append(dict(contrast=label,test_index=t,environment=env[t],mean_image_delta=eff[k,t],
               contribution_pp=50*eff[k,t]/(u if u[t] else v).sum()))
    return result,per_seed,by_pair,influence,boot

def analyze(data,dest,devfile=None):
    y,e,sp,ids=[data[k] for k in ['y','env','split','ids']]
    ref,z,win=data['ref'],data['scores'],data['winner']
    assert data['methods'].tolist()==names
    n=len(y)
    assert len(set(ids))==n and z.shape==(10,50,8,n,2) and ref.shape==(10,2,n,2) and win.shape==(10,50,8)
    assert np.isfinite(z).all() and np.isfinite(ref).all()
    assert np.array_equal(sp=='test_unseen',np.isin(e,['bed','car']))
    first=ref.argmax(-1)==y
    old=first[:,None,[0,0,0,0,1,0,0,0],:]
    new=z.argmax(-1)==y
    diff=new.astype(np.int8)-old.astype(np.int8)
    assert not diff[win<0].any() and np.array_equal(diff[:,:20,2],diff[:,:20,3])
    assert np.array_equal(win[:,:20,2],win[:,:20,3])
    masks={'seen':sp=='test_seen','bed':e=='bed','car':e=='car','other':sp=='test_non_target'}
    sub={g+'_'+l:(e==g)&(y==a) for g in ['bed','car'] for a,l in enumerate(['cat','dog'])}
    masks.update(sub)
    metrics={'active':(win>=0).astype(int)}
    baseline=[]; raw=[]; dev={}
    if devfile is not None:
        with devfile.open(encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key=(int(row['seed']),int(row['block']),names.index(row['method']))
                assert win[key]==int(row['selected'])
                for k in ['dev_macro_gain_pp','dev_break_pct','feedback_fixed','feedback_broken']:
                    if k not in dev:dev[k]=np.full(win.shape,np.nan)
                    dev[k][key]=float(row[k])
        assert all(np.isfinite(a).all() for a in dev.values())
        metrics.update(dev)
    for g,mask in masks.items():
        size=int(mask.sum()); assert size>0
        for s in range(10):
            for r,rep in enumerate(['concepts','visual']):
                hit=int(first[s,r,mask].sum())
                baseline.append(dict(seed=s,representation=rep,group=g,n=size,correct=hit,accuracy_pct=100*hit/size))
        init=np.broadcast_to(old[...,mask].sum(-1),win.shape)
        fixed=(diff[...,mask]==1).sum(-1); broken=(diff[...,mask]==-1).sum(-1)
        assert np.all(init>0)
        metrics[g+'_pp']=100*(fixed-broken)/size
        metrics[g+'_break_pct']=100*broken/init
        metrics[g+'_initial_pct']=100*init/size
        metrics[g+'_final_pct']=100*(init+fixed-broken)/size
        metrics[g+'_fixed']=fixed;metrics[g+'_broken']=broken
        for s,b,m in np.ndindex(win.shape):
            raw.append(dict(seed=s,block=b,q=1+int(b>=20),contexts='+'.join(conditions[b//5]),draw=20261115+b%5,
                method=names[m],selected=win[s,b,m],group=g,n=size,initial_correct=init[s,b,m],
                fixed=fixed[s,b,m],broken=broken[s,b,m],correct=init[s,b,m]+fixed[s,b,m]-broken[s,b,m]))
    metrics['transfer_pp']=(metrics['bed_pp']+metrics['car_pp'])/2
    metrics['transfer_break_pct']=(metrics['bed_break_pct']+metrics['car_break_pct'])/2
    for a in ['initial','final']:
        metrics['minimum_'+a+'_pct']=np.minimum.reduce([metrics[g+'_'+a+'_pct'] for g in sub])
    metrics['minimum_pp']=metrics['minimum_final_pct']-metrics['minimum_initial_pct']
    metrics['other_over_limit']=(metrics['other_break_pct']>1).astype(int)
    metrics['changed_test_images']=np.count_nonzero(diff,axis=-1)
    metrics['improved_unseen']=(metrics['transfer_pp']>0).astype(int)
    metrics['harmed_unseen']=(metrics['transfer_pp']<0).astype(int)
    table(dest/'raw_counts.csv',raw);table(dest/'baseline.csv',baseline)
    groups=[];single=[];repl=[];stability=[]
    for q,sl in [(1,slice(0,20)),(2,slice(20,50))]:
        for policy,ms in policies.items():
            a={k:np.take(v[:,sl,:],ms,axis=2) for k,v in metrics.items()}
            values={k:float(x.mean()) for k,x in a.items()}
            groups.append(dict(q=q,policy=policy,runs=a['active'].size,edits=int(a['active'].sum()),**values))
            for s in range(10):
                single.append(dict(q=q,policy=policy,seed=s,**{k:float(x[s].mean()) for k,x in a.items()}))
        for m,label in enumerate(names):
            subwin=win[:,sl,m]
            same=(new[:,sl,m]==new[0:1,sl,m]).all((0,2))
            stable=(subwin==subwin[:1]).all(0)
            stability.append(dict(q=q,method=label,n_blocks=subwin.shape[1],same_choice=int(stable.sum()),
                  same_test_predictions=int(same.sum()),test_images_ever_changed=int((diff[:,sl,m]!=0).any((0,1)).sum())))
            if m>=5:repl.append(dict(q=q,method=label,**{k:float(x[:,sl,m].mean()) for k,x in metrics.items()}))
    table(dest/'methods.csv',groups);table(dest/'methods_by_seed.csv',single)
    table(dest/'random_replicas.csv',repl);table(dest/'stability.csv',stability)
    result,per_seed,by_pair,influence,boot=primary(diff,e)
    table(dest/'primary.csv',result);table(dest/'primary_by_seed.csv',per_seed);table(dest/'primary_by_pair.csv',by_pair)
    table(dest/'image_contributions.csv',influence)
    np.save(dest/'bootstrap.npy',boot)
    w={r:dict(distinct_test_vectors=int(len(np.unique(first[:,k],axis=0))),
             min_margin=float(np.min(abs(ref[:,k,:,1]-ref[:,k,:,0])))) for k,r in enumerate(['concepts','visual'])}
    w['min_selected_margin']=float(np.min(abs(z[...,1]-z[...,0])))
    w['baseline_ties']=int((ref[...,0]==ref[...,1]).sum())
    w['selected_ties']=int((z[...,0]==z[...,1]).sum())
    write(dest/'initial_stability.json',w)
    return result,groups

def main():
    assert __debug__
    done=json.loads((EV/'test_done.json').read_text())
    plan=json.loads((EV/'freeze.json').read_text())
    for f in [RUN/'heldout.npz',EV/'freeze.json',EV/'dev.csv',Path(__file__).resolve()]:
        key=f.relative_to(D.parent).as_posix()
        assert sha(f)=={**done['hashes'],**plan['hashes']}[key]
    dest=D/'results';dest.mkdir()
    result,groups=analyze(load(RUN/'heldout.npz'),dest,EV/'dev.csv')
    print(result)
    for r in groups:print(r['q'],r['policy'],r['edits'],r['runs'],*(round(r[k],4) for k in ['dev_macro_gain_pp','seen_pp','bed_pp','car_pp','transfer_pp','other_pp','other_break_pct','minimum_pp']))
    write(EV/'analyzed.json',dict(source=sha(RUN/'heldout.npz'),files={f.name:sha(f) for f in sorted(dest.glob('*'))}))
if __name__=='__main__':main()
