from shared import *
lock=digest([ROOT/p for p in dev.INPUTS+dev.CODE]+[D/'PLAN.md',SRC/'shared.py',Path(__file__).resolve()])
write(EV/'design.json',dict(utc=now(),sha=lock,torch=torch.__version__,numpy=np.__version__,python=sys.version,backend=torch.__config__.show(),cpu_threads=4,device='cpu'))
start=time.perf_counter()
ids,e,y,sp,norm,xs=loaddev()
np.savez(RUN/'safe.npz',ids=ids,e=e,y=y,split=sp,**norm)
tr=sp=='train';pool=sp=='feedback_pool';val=sp=='dev'
Y=torch.tensor(y,dtype=torch.long)
audit=[];complete=[]
for s in range(10):
    ww={};row=dict(seed=s)
    for r in reps:
        h=core.fit_head(xs[r][tr],Y[tr],seed=s)
        ww[r+'_w']=h.weight.numpy();ww[r+'_b']=h.bias.numpy()
        pred=dev.predict(h,xs[r]);ww[r+'_logits']=pred
        err=(pred.argmax(1)!=y)
        row[r]=dict(train_correct=int((tr&~err).sum()),dev_correct=int((val&~err).sum()),pool_errors=int((pool&err).sum()))
        if s==0:
            with np.load(ROOT/f'artifacts/initial/{r}_seed0.npz') as saved:
                row[r]['old_weight_gap']=float(abs(ww[r+'_w']-saved['weight']).max())
                row[r]['old_bias_gap']=float(abs(ww[r+'_b']-saved['bias']).max())
        if r=='concepts':
            counts={f'{v}_{k}':int((pool&err&(e==v)&(y==k)).sum()) for v in cfg['observed_environments'] for k in (0,1)}
            row['cells']=counts
            row['insufficient']={'+'.join(c):[f'{v}_{k}' for v in c for k in (0,1) if counts[f'{v}_{k}']<2//len(c)] for c in conds}
            row['feasible']=sum(not b for b in row['insufficient'].values())
            if row['feasible']==10:complete.append(s)
    np.savez(RUN/f'head{s}.npz',**ww)
    audit.append(row);print(s,row['cells'],row['feasible'],row['concepts'],row['visual'])
check(lock)
write(EV/'heads.json',dict(complete=complete,audit=audit,seconds=time.perf_counter()-start,utc=now(),test_predictions=0,hashes=digest(sorted(RUN.glob('*.npz')))))
print('eligible',complete)

