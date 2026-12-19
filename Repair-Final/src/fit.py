from shared import *
import shutil
H=read(EV/'heads.json')
def fit(s):
    dest=RUN/f's{s}';dest.mkdir()
    heads=initial(s)
    ref=sp=='reference';val=sp=='dev'
    ori={r:dev.predict(heads[r],xs[r]) for r in reps}
    old={r:x[val].argmax(1) for r,x in ori.items()}
    fits=0; allblocks=[];start=time.perf_counter()
    for c,obs in enumerate(conds):
        for d,seed in enumerate(draws):
            assert time.perf_counter()-begin<7200 and shutil.disk_usage(D).free>2**30
            b=5*c+d
            sel=core.sample_feedback(ori['concepts'].argmax(1),y,e,sp=='feedback_pool',obs,4,seed)
            assert len(set(sel))==4
            pred=np.empty((8,12,len(y),2),np.float32)
            dw_all=np.zeros((8,3,2,512),np.float32);db_all=np.zeros((8,3,2),np.float32)
            cols=np.full((8,3,4),-1,np.int16)
            gg=np.empty((8,12),float);bb=np.empty((8,12),int);norm=np.empty_like(gg);win=[]
            for m,M in enumerate(methods):
                r='visual' if m==4 else 'concepts';h=heads[r];x=xs[r]
                opts=[]
                for pi,lam in enumerate(cfg['preservation']):
                    if m==3 and c<4:
                        dw=torch.tensor(dw_all[2,pi,:,:64]);db=torch.tensor(db_all[2,pi]);col=cols[2,pi]
                    elif m<5:
                        dw,db,info=dev.fit_delta(h,x[sel],Y[sel],E[sel],x[ref],dev.METHODS[m],lam,cfg)
                        col=info['columns'];fits+=1
                    else:
                        edit,info=core.repair(h,x[sel],Y[sel],E[sel],x[ref],mode='pooled',k=4,preservation=lam,magnitude=.01,steps=160,lr=.02,selection='random',seed=randomseed(m,c,d))
                        dw=edit.weight-h.weight;db=edit.bias-h.bias;col=info['columns'];fits+=1
                    if m not in [0,1,4]:cols[m,pi]=col
                    dw_all[m,pi,:,:dw.shape[1]]=dw.numpy();db_all[m,pi]=db.numpy()
                    for ai,alpha in enumerate(cfg['alpha']):
                        j=pi*4+ai
                        z=dev.predict(dev.scaled_head(h,dw,db,alpha),x) if ai else ori[r]
                        pred[m,j]=z
                        met=dev.score_predictions(old[r],z[val].argmax(1),y[val],e[val])
                        gg[m,j]=met['macro_gain'];bb[m,j]=met['broken']
                        norm[m,j]=float(torch.sqrt((dw*alpha).square().sum()+(db*alpha).square().sum()))
                        opts.append(dict(candidate_id=f'{j:02d}',dev=met,delta_norm=norm[m,j]))
                win.append(int(dev.select_candidate(opts,'-1')['candidate_id']))
            np.savez(dest/f'b{b:02d}.npz',sel=sel,logits=pred,dw=dw_all,db=db_all,columns=cols,gain=gg,broken=bb,norm=norm,winner=np.array(win))
            allblocks.append(dict(block=b,env=obs,draw=seed,images=ids[sel].tolist(),winner=win))
        print('seed',s,'contexts',obs,'fits',fits,'seconds',round(time.perf_counter()-start,1),flush=True)
    assert fits==1140
    write(dest/'summary.json',dict(seed=s,seconds=time.perf_counter()-start,fits=fits,scores=4900,blocks=allblocks,methods=methods,utc=now(),test_predictions=0,hashes=digest(sorted(dest.glob('*.npz')))))
if __name__=='__main__':
    begin=time.perf_counter()
    check(read(EV/'design.json')['sha']);check(H['hashes'])
    ids,e,y,sp,_,xs=loaddev()
    E=torch.tensor([sorted(set(e)).index(v) for v in e])
    Y=torch.tensor(y,dtype=torch.long)
    assert H['complete']==list(range(10))
    code=digest([Path(__file__).resolve(),SRC/'shared.py',EV/'heads.json',EV/'design.json'])
    write(EV/'training_lock.json',dict(utc=now(),hashes=code))
    for s in H['complete']:
        fit(s)
        assert sum(f.stat().st_size for f in RUN.rglob('*.npz'))<5*2**30
    check(code)
    write(EV/'development_done.json',dict(seconds=time.perf_counter()-begin,utc=now(),hashes=digest(sorted(RUN.glob('s*/summary.json'))),test_predictions=0))

