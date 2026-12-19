"""Independent pre-test audit of saved updates, logits and decisions. No test inference."""
from shared import *
import csv, argparse, collections

def table(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]));out.writeheader();out.writerows(rows)

def audit(limit=None):
    start=time.perf_counter()
    H=read(EV/'heads.json');I=read(EV/'design.json');T=read(EV/'training_lock.json')
    check(I['sha']);check(H['hashes']);check(T['hashes'])
    assert I['device']=='cpu' and I['torch']==torch.__version__ and I['numpy']==np.__version__
    assert H['complete']==list(range(10)) and not H['test_predictions']
    assert not (EV/'test_open.json').exists()
    if limit is None:
        done=read(EV/'development_done.json')
        check(done['hashes']); assert len(done['hashes'])==10 and not done['test_predictions']
    ids,e,y,sp,st,xs=loaddev()
    assert len(set(ids))==len(y)==2466
    with np.load(RUN/'safe.npz') as z:
        for k,a in dict(ids=ids,e=e,y=y,split=sp,**st).items():np.testing.assert_array_equal(z[k],a)
    val=sp=='dev'; pool=sp=='feedback_pool'
    cells=[val&(e==g)&(y==c) for g in sorted(set(e[val])) for c in range(2)]
    assert len(cells)==8 and all(k.sum()>0 for k in cells)
    devcells={str(g)+'_'+str(c):int(np.sum(val&(e==g)&(y==c))) for g in sorted(set(e[val])) for c in range(2)}
    prior,=(ROOT/'artifacts/development_v2').glob('seed0-*/selections.json')
    hist={(row['block'],row['method']):row['candidate_id'] for row in read(prior)}
    assert len(hist)==250
    rows=[];hist_diff=[];pick=[];img=[];initials=[];devpred=[];wfull=[];baseweights=[]
    n=limit or 10
    outw=np.zeros((n,50,8,2,512),np.float32);outb=np.zeros((n,50,8,2),np.float32)
    for s in range(n):
        folder=RUN/f's{s}'; info=read(folder/'summary.json')
        assert info['methods']==methods and info['seed']==s and not info['test_predictions']
        assert len(info['blocks'])==len(info['hashes'])==50 and info['fits']==1140 and info['scores']==4900
        check(info['hashes'])
        with np.load(RUN/f'head{s}.npz') as f: h={k:f[k] for k in f.files}
        ok={};preds={};baseline=[]
        for r in reps:
            a=(torch.mm(xs[r],torch.tensor(h[r+'_w']).t())+torch.tensor(h[r+'_b'])).numpy()
            assert np.isfinite(a).all() and np.array_equal(a,h[r+'_logits'])
            preds[r]=a.argmax(1)
            ok[r]=preds[r]==y
            assert np.sum(ok[r]&val)==H['audit'][s][r]['dev_correct']
            assert np.sum(~ok[r]&pool)==H['audit'][s][r]['pool_errors']
            baseline.append(preds[r])
        baseweights.append([h[r+'_w'].tobytes()+h[r+'_b'].tobytes() for r in reps])
        initials.append(baseline)
        allsel=[];winners=[];dvecs=[]
        for b in range(50):
            c,d=divmod(b,5);obs=conds[c]
            record=info['blocks'][b]
            assert (record['block'],tuple(record['env']),record['draw'])==(b,obs,draws[d])
            with np.load(folder/f'b{b:02d}.npz') as f: z={k:f[k] for k in f.files}
            assert z['logits'].shape==(8,12,2466,2) and np.isfinite(z['logits']).all()
            expected=[];rng=np.random.Generator(np.random.PCG64(draws[d]))
            for g in obs:
                for l in (0,1):
                    eligible=np.where(pool&~ok['concepts']&(e==g)&(y==l))[0]
                    expected.extend(rng.choice(eligible,2//len(obs),replace=False))
            assert len(set(expected))==4 and expected==z['sel'].tolist() and ids[expected].tolist()==record['images']
            allsel.append(expected)
            if c<4:
                for k in ['logits','dw','db','columns','gain','broken','norm','winner']:
                    assert np.array_equal(z[k][2],z[k][3]),(s,b,k)
            winners.append(z['winner']);selected_dev=[]
            for m,M in enumerate(methods):
                r='visual' if m==4 else 'concepts';width=xs[r].shape[1]
                assert not z['dw'][m,:,:,width:].any()
                if m not in (0,4):assert not z['db'][m].any()
                if m>=5:
                    rand=np.random.Generator(np.random.PCG64(2026121900+1000*(m-5)+10*c+d))
                    chosen=[]
                    for _ in range(4): chosen.append(int(rand.choice([v for v in range(64) if v not in chosen])))
                orig=ok[r]; n0=int(orig[val].sum())
                W=torch.tensor(h[r+'_w']);B=torch.tensor(h[r+'_b'])
                options=[];picks=[]
                for pi in range(3):
                    dW=torch.tensor(z['dw'][m,pi,:,:width]);dB=torch.tensor(z['db'][m,pi]);cols=z['columns'][m,pi]
                    if m in [2,3,5,6,7]:
                        assert len(set(cols))==4 and min(cols)>=0 and max(cols)<64
                        assert not dW[:,[k for k in range(64) if k not in cols]].any()
                        if m>=5:assert cols.tolist()==chosen
                    for ai,alpha in enumerate([0.,.25,.5,1.]):
                        j=4*pi+ai
                        ww=W+alpha*dW;bb=B+alpha*dB
                        reconstructed=(torch.mm(xs[r],ww.t())+bb).numpy()
                        assert np.array_equal(reconstructed,z['logits'][m,j]),(s,b,m,j,'logits')
                        new=reconstructed.argmax(1)==y
                        diff=new.astype(int)-orig.astype(int)
                        gain=float(np.mean([int(diff[k].sum())/int(k.sum()) for k in cells]))
                        broke=int(np.sum(val&orig&~new))
                        norm=float(torch.sqrt((alpha*dW).square().sum()+(alpha*dB).square().sum()))
                        assert np.isfinite(norm) and norm==z['norm'][m,j]
                        assert gain==z['gain'][m,j] and broke==z['broken'][m,j]
                        if 100*broke<=n0 and gain>0: options.append((-gain,broke,norm,j))
                        picks.append((ww,bb,new,gain,broke,norm))
                j=min(options)[-1] if options else -1
                assert j==int(z['winner'][m])==record['winner'][m],(s,b,m,j)
                ww,bb,new,gain,broke,norm=picks[j if j!=-1 else 0]
                outw[s,b,m,:,:width]=ww.numpy()
                outb[s,b,m]=bb.numpy()
                selected_dev.append(new[val].copy())
                if s==0 and m<5:
                    block=f's0-c{c:02d}-d{d:02d}';name=dev.METHODS[m][0]
                    cid=block+('-M0_'+r if j<0 else f'-{name}-p{j//4:02d}-a{j%4:02d}')
                    if hist[block,name]!=cid:hist_diff.append([cid,hist[block,name]])
                rows.append(dict(seed=s,block=b,environments='+'.join(obs),q=len(obs),draw=draws[d],method=M,
                    selected=j,alpha=0 if j<0 else cfg['alpha'][j%4],preservation='' if j<0 else cfg['preservation'][j//4],
                    columns='' if j<0 or m in (0,1,4) else ' '.join(map(str,z['columns'][m,j//4])),
                    dev_initial_correct=n0,dev_fixed=int(np.sum(val&~orig&new)),dev_broken=broke,dev_macro_gain_pp=100*gain,
                    dev_break_pct=100*broke/n0,delta_norm=norm,feasible_options=len(options),
                    feedback_fixed=int((~orig[expected]&new[expected]).sum()),feedback_broken=int((orig[expected]&~new[expected]).sum()),
                    feedback_initial_errors=int((~orig[expected]).sum())))
            dvecs.append(selected_dev)
        pick.append(winners);img.append(allsel);devpred.append(dvecs)
        print('independent development replay',s,'historical ID mismatches',len(hist_diff),'elapsed',round(time.perf_counter()-start,2),flush=True)
    pick=np.array(pick);img=np.array(img);ii=np.array(initials);vv=np.array(devpred)
    assert (img==img[0]).all()
    count=collections.Counter(ids[img[0].reshape(-1)].tolist())
    def identical(x):return int(np.all(x==x[:1],axis=0).sum())
    stability={M:dict(same_winner_blocks=identical(pick[:,:,m]),same_dev_predictions=int(np.all(vv[:,:,m]==vv[:1,:,m],axis=(0,2)).sum()),
      active_q1=int((pick[:,:20,m]>=0).sum()),active_q2=int((pick[:,20:,m]>=0).sum())) for m,M in enumerate(methods)}
    evidence=dict(seeds=n,blocks=50*n,options=4900*n,unique_fits=1140*n,decisions=400*n,prior_checked=250,prior_discrepancies=hist_diff,
        unique_non_test_predictions={r:len(np.unique(ii[:,k,:],axis=0)) for k,r in enumerate(reps)},
        unique_parameters={r:len(set(a[k] for a in baseweights)) for k,r in enumerate(reps)},
        unique_pool_error_sets={r:len(np.unique(ii[:,k,pool]!=y[pool],axis=0)) for k,r in enumerate(reps)},
        unique_feedback_images=len(count),feedback_slots=200,most_frequent=max(count.values()),
        unique_sets=len(set(tuple(sorted(t)) for t in img[0])),cells=devcells,
        visual_feedback_errors=int((ii[0,1,img[0]]!=y[img[0]]).sum()),stable=stability,test_predictions=0)
    print(json.dumps(evidence,indent=1)[:2200])
    if limit is not None:return
    assert not hist_diff and not (EV/'verified.json').exists() and not (RUN/'selected.npz').exists()
    table(EV/'dev.csv',rows)
    np.savez(RUN/'selected.npz',w=outw,b=outb,winner=pick,ids=ids[img],dev_correct=vv,methods=methods)
    for k in (H['hashes'],T['hashes'],done['hashes'],I['sha']):check(k)
    evidence.update(utc=now(),seconds=time.perf_counter()-start,hashes=digest([SRC/'verify.py',prior,EV/'training_lock.json',EV/'development_done.json',EV/'dev.csv',RUN/'selected.npz']))
    write(EV/'verified.json',evidence)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',type=int,default=None,choices=range(1,11))
    audit(parser.parse_args().preview)
