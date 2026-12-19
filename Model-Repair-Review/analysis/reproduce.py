from pathlib import Path
import numpy as np,json,csv,collections
root=Path(__file__).resolve().parent
p=next((root.parent.parent/'artifacts/development_v2').glob('seed0-*-full-*'))
read=lambda name:json.loads((p/name).read_text())
a=np.load(p/'initial.npz')
assert set(a['split'])=={'train','dev','feedback_pool','reference'}
idx=a['split']=='dev'
y=a['y'][idx]; env=a['environment'][idx]
groups=[np.flatnonzero((env==e)&(y==k)) for e in sorted(set(env)) for k in (0,1)]
assert len(y)==182 and len(groups)==8
base={r:a[r+'_logits'][idx].argmax(1)==y for r in ('concepts','visual')}
fb={b['block']:b for b in read('feedback.json')}
saved={(s['block'],s['method']):s['candidate_id'] for s in read('selections.json')}
rows=[json.loads(l) for l in (p/'candidates.jsonl').read_text().splitlines()]
assert len(rows)==3100 and len(saved)==250 and len(fb)==50
pool=collections.defaultdict(list)
def measure(pred,old,gs):
    inds=np.concatenate(gs)
    gain=np.mean([(pred[g].astype(float)-old[g]).mean() for g in gs])
    broken=int((old[inds]&~pred[inds]).sum())
    return gain,broken,broken/old[inds].sum()
for r in rows:
    key=r['candidate_id'];old=base[r['representation']]
    with np.load(p/'candidates'/(key+'.npz')) as z:
        pred=z['logits'][idx].argmax(1)==y
    score=measure(pred,old,groups)
    assert np.allclose(score,[r['dev'][k] for k in ('macro_gain','broken','break_rate')],rtol=0,atol=1e-12)
    if not r['method'].startswith('M0'):pool[r['block'],r['method']].append((key,pred,r['delta_norm']))
def choose(opts,old,gs):
    order=[]
    for key,pred,norm in opts:
        gain,br,rate=measure(pred,old,gs)
        if gain>0 and rate<=.01 and np.isfinite(norm):order.append((-gain,br,norm,key,pred))
    return min(order)[3:] if order else (None,old)
# Post-hoc stress test, rotating one development environment out of candidate choice.
results=[]
for (b,m),opts in pool.items():
    rep='visual' if m.startswith('visual') else 'concepts';old=base[rep]
    k,full=choose(opts,old,groups)
    assert (k or b+'-M0_'+rep)==saved[b,m]
    cross=old.copy();n=0
    for e in sorted(set(env)):
        kk,pp=choose(opts,old,[g for g in groups if env[g[0]]!=e])
        cross[env==e]=pp[env==e];n+=int(kk is not None)
    gain,broken,br=measure(full,old,groups)
    cg,cb,cbr=measure(cross,old,groups)
    results.append(dict(block=b,method=m,q=len(fb[b]['environments']),contexts='+'.join(fb[b]['environments']),repair=int(k is not None),gain_pp=gain*100,broken=broken,break_pct=br*100,rotated_gain_pp=cg*100,rotated_broken=cb,rotated_break_pct=cbr*100,rotated_repairs=n,rotated_fixed=int((~old&cross).sum())))
assert len(results)==250
with (root/'development.csv').open('w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
for m in sorted(set(x['method'] for x in results)):
    for q in (1,2):
        a1=[x for x in results if x['method']==m and x['q']==q]
        print(m,q,len(a1),sum(x['repair'] for x in a1),*[round(np.mean([x[f] for x in a1]),5) for f in ['gain_pp','break_pct','rotated_gain_pp','rotated_break_pct']],*[sum(x[f] for x in a1) for f in ['rotated_repairs','rotated_fixed','rotated_broken']])
ids=set(v for x in fb.values() for v in x['feedback_ids'])
v=a['visual_logits'].argmax(1)!=a['y']
print('distinct feedback',len(ids),'visual errors among 200 uses',sum(int(v[np.where(a['image_ids']==i)[0][0]]) for x in fb.values() for i in x['feedback_ids']))
print('unique feedback sets',len(set(tuple(sorted(x['feedback_ids'])) for x in fb.values())))

# Additional post-hoc comparator. Keep each fold size, mix all environments.
rng=np.random.default_rng(20261219)
sizes=[int(sum(env==e)) for e in sorted(set(env))]
folds=[]; rejected=0
while len(folds)<100:
    partition=np.split(rng.permutation(len(y)),np.cumsum(sizes)[:-1])
    masks=np.zeros((4,len(y)),bool)
    for i,ix in enumerate(partition):masks[i,ix]=True
    if any(not (~masks[:,g]).any(1).all() for g in groups):
        rejected+=1;continue
    folds.append(masks)
hold=np.array(folds).reshape(-1,len(y))
train=~hold
out=[]
for (b,m),opts in pool.items():
    old=base['visual' if m.startswith('visual') else 'concepts']
    opts=sorted(opts,key=lambda x:(x[2],x[0]))
    pred=np.stack([x[1] for x in opts])
    diff=pred.astype(int)-old
    gg=np.stack([(diff[:,g]@train[:,g].T)/train[:,g].sum(1) for g in groups],axis=-1).mean(-1)
    bb=(old&~pred).astype(int)@train.T
    valid=(gg>0)&(100*bb<=(old.astype(int)@train.T))
    gains=np.where(valid,gg,-np.inf)
    match=(gains==gains.max(0))&valid
    win=np.where(match,bb,999).argmin(0)
    chosen=np.where(valid.any(0)[:,None],pred[win],old)
    for j in (0,1,2,3,396,397,398,399):
        k0,pr=choose(opts,old,[g[train[j,g]] for g in groups])
        assert np.array_equal(chosen[j,hold[j]],pr[hold[j]])
    pooled=(chosen & hold).reshape(-1,4,len(y)).any(1)
    g=np.mean([(pooled[:,ix].astype(int)-old[ix]).mean(1) for ix in groups],0)
    breaks=(old&~pooled).sum(1)/old.sum()
    out.extend((b,m,len(fb[b]['environments']),i,v*100,breaks[i]*100) for i,v in enumerate(g))
with (root/'mixed_folds.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['block','method','q','partition','gain_pp','break_pct']);w.writerows(out)
print('fold sizes and rejected',sizes,rejected)
for m in sorted(set(x[1] for x in out)):
    for q in (1,2):
        v=np.array([x[4:] for x in out if x[1:3]==(m,q)]).reshape(-1,100,2).mean(0)
        print(m,q,v.mean(0),np.percentile(v[:,0],[5,95]))

