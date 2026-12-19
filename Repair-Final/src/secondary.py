"""Fixed descriptive breakdowns of the primary comparisons, coverage in other methods, and RQ2/RQ3. No model selection."""
from analysis import *
def rows(f):
    with f.open(encoding='utf-8') as h:return list(csv.DictReader(h))
def contrast(rows0,method_indices):
    # Inputs have seed, block, method axes. Average the random runs after computing outcomes.
    return np.take(rows0,method_indices,axis=2).mean(axis=2).reshape(10,10,5)
def compare(result,devfile,dest):
    opts=rows(devfile)
    arr={k:np.full((10,50,8),np.nan) for k in ('transfer','other','damage','minimum','active','feedback','dev','bed','car')}
    for row in opts:
        i=int(row['seed']),int(row['block']),names.index(row['method'])
        arr['active'][i]=(int(row['selected'])>=0)
        arr['feedback'][i]=float(row['feedback_fixed'])-float(row['feedback_broken'])
        arr['dev'][i]=float(row['dev_macro_gain_pp'])
    gmin0=np.full((10,50,8),np.inf);gmin1=gmin0.copy()
    for r in rows(result/'raw_counts.csv'):
        i=int(r['seed']),int(r['block']),names.index(r['method'])
        group=r['group'];before=int(r['initial_correct']);n=int(r['n']);after=int(r['correct'])
        if group in ('bed','car','other'):arr[group][i]=100*(after-before)/n
        if group=='other':arr['damage'][i]=100*int(r['broken'])/before
        if '_' in group:
            gmin0[i]=min(gmin0[i],100*before/n);gmin1[i]=min(gmin1[i],100*after/n)
    arr['transfer']=(arr['bed']+arr['car'])/2
    arr['minimum']=gmin1-gmin0
    assert all(np.isfinite(x).all() for x in arr.values())
    effects=[];draws=[];events=[]
    for measure,v in arr.items():
        met={method:contrast(v,idx) for method,idx in policies.items()}
        contrasts={}
        for method,x in met.items():
            p=np.stack([x[:,4+t]-.5*(x[:,a]+x[:,b]) for t,(a,b) in enumerate(pairs)],axis=1)
            assert np.isclose(p.mean(),x[:,4:].mean()-x[:,:4].mean())
            contrasts['coverage_'+method]=p
        for x,y in [('sparse','random'),('sparse','dense'),('sparse','fixed'),('worst','sparse'),('sparse','visual')]:
            contrasts[x+'_minus_'+y]=met[x][:,4:]-met[y][:,4:]
        for label,x in contrasts.items():
            by_seed=x.mean((1,2));by_draw=x.mean((0,1));by_pair=x.mean((0,2))
            effects.append(dict(measure=measure,contrast=label,mean=x.mean(),
               seed_min=by_seed.min(),seed_max=by_seed.max(),seed_sd=by_seed.std(ddof=1),
               draw_min=by_draw.min(),draw_max=by_draw.max(),draw_sd=by_draw.std(ddof=1),
               pair_min=by_pair.min(),pair_max=by_pair.max()))
            if measure=='transfer':
                draws.extend(dict(contrast=label,draw=20261115+i,mean_transfer_pp=value) for i,value in enumerate(by_draw))
    for name,ms in policies.items():
        for q,seq in [(1,range(20)),(2,range(20,50))]:
            indices=list(itertools.product(range(10),seq,ms))
            active=[i for i in indices if arr['active'][i]]
            subset=[arr['transfer'][i] for i in active]
            events.append(dict(policy=name,q=q,n=len(indices),active=len(active),positive=sum(int(t>0) for t in subset),
              zero=sum(int(t==0) for t in subset),negative=sum(int(t<0) for t in subset),
              mean_if_active=np.mean(subset) if subset else '',other_break_gt1=sum(int(arr['damage'][i]>1) for i in indices),
              mean_net_feedback_fixes=np.mean([arr['feedback'][i] for i in indices])))
    lookup={t['contrast']:t for t in rows(result/'primary.csv')}
    for row in effects:
        if row['measure']=='transfer' and row['contrast'] in ('coverage_sparse','sparse_minus_random'):
            np.testing.assert_allclose(row['mean'],float(lookup['coverage' if row['contrast']=='coverage_sparse' else 'columns']['transfer_pp']),atol=1e-12)
    table(dest/'descriptive.csv',effects);table(dest/'draw_sensitivity.csv',draws);table(dest/'edits.csv',events)
def main():
    assert __debug__
    path=D/'results';extra=D/'diagnostics'
    assert json.loads((EV/'audit_test.json').read_text())['verified']
    assert sha(Path(__file__).resolve())==json.loads((EV/'freeze.json').read_text())['hashes']['Repair-Final/src/secondary.py']
    extra.mkdir()
    compare(path,EV/'dev.csv',extra)
    print('Descriptive summaries complete. No model inference.')
if __name__=='__main__':main()
