"""Pre-test descriptive checks. Uses only training tags and non-test head scores."""
from shared import *
from verify import table
assert __debug__ and not (EV/'test_open.json').exists()
check(read(EV/'design.json')['sha'])
check(read(EV/'heads.json')['hashes'])
ids,e,y,sp,norm,xs=loaddev()
tr=sp=='train'; pool=sp=='feedback_pool'
pbank=read(ROOT/'configs/concepts.json')['concepts']
trainrows=[r for r in read(ROOT/dev.INPUTS[0]) if r['split']=='train']
assert [str(t['image_id']) for t in trainrows]==ids[tr].tolist()
a=[]
for tag,prompt in [('cat','a cat'),('dog','a dog'),('wall','a wall'),('window','a window'),('ground','the ground'),('table','a table'),('bed','a bed'),('car','a car')]:
    label=np.array([r['label']==tag if tag in ['cat','dog'] else tag in r['contexts'] for r in trainrows],bool)
    v=xs['concepts'][tr,pbank.index(prompt)].numpy()
    for cat in (['all'] if tag in ['cat','dog'] else ['all','cat','dog']):
        sub=np.ones(len(v),bool) if cat=='all' else y[tr]==int(cat=='dog')
        p=v[sub&label];m=v[sub&~label]
        assert min(len(p),len(m))>0
        dif=p[:,None]-m[None,:]
        auc=float(((dif>0).sum()+.5*(dif==0).sum())/dif.size)
        a.append(dict(prompt=prompt,tag=tag,subset=cat,n_pos=len(p),n_other=len(m),train_pair_auc=auc))
table(EV/'training_tag_check.csv',a)
severity=[];base=[];seen=[]
for s in range(10):
    with np.load(RUN/f'head{s}.npz') as h:
        z=[h[r+'_logits'].astype(float) for r in reps]
    pp=[np.exp(x-x.max(1,keepdims=True)) for x in z]
    confidence=[a.max(1)/a.sum(1) for a in pp]
    hit=[x.argmax(-1)==y for x in z]
    for r in range(2):
        for split in ['train','feedback_pool','reference','dev']:
            which=sp==split
            base.append(dict(seed=s,head=reps[r],split=split,n=int(which.sum()),correct=int((which&hit[r]).sum()),
                mean_max_softmax=float(confidence[r][which].mean()),mean_error_max_softmax=float(confidence[r][which&~hit[r]].mean())))
    sel=[]
    for c,cond in enumerate(conds):
        for d,seed in enumerate(draws):
            ix=core.sample_feedback(z[0].argmax(-1),y,e,pool,cond,4,seed)
            assert len(set(ix))==4 and not hit[0][ix].any()
            severity.append(dict(seed=s,block=5*c+d,q=len(cond),environments='+'.join(cond),draw=seed,
              concept_error_confidence=float(confidence[0][ix].mean()),visual_error_slots=int((~hit[1][ix]).sum()),
              visual_confidence=float(confidence[1][ix].mean()),images=' '.join(ids[ix])))
            sel.append(ix)
    seen.append(sel)
table(EV/'initial_accuracy.csv',base);table(EV/'feedback.csv',severity)
assert np.all(np.array(seen)==np.array(seen)[0])
for t in a:
    if t['subset']=='all':print(t['tag'],t['n_pos'],t['n_other'],round(t['train_pair_auc'],4))
for q in [1,2]:
    f=[t for t in severity if t['q']==q]
    print(q,'mean confidence on errors',np.mean([t['concept_error_confidence'] for t in f]),'visual errors per seed',sum(t['visual_error_slots'] for t in f)/10)
write(EV/'diagnostics.json',dict(utc=now(),hashes=digest([SRC/'diagnose.py',EV/'training_tag_check.csv',EV/'initial_accuracy.csv',EV/'feedback.csv']),
      note='Training label retrieval and non-test diagnostics only. Exploratory. No data-dependent changes to selection.'))
