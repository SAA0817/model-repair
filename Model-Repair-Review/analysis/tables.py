from pathlib import Path
import csv,statistics
p=Path('.')
a=list(csv.DictReader(open('development.csv')))
b=list(csv.DictReader(open('mixed_folds.csv')))
methods=['concept_dense_bias_pooled','concept_dense_fixed_bias_pooled','concept_sparse_pooled','concept_sparse_consistent','visual_dense_bias_pooled']
names=['Dense concept, free bias','Dense concept, fixed bias','Sparse, pooled','Sparse, worst context','Dense visual, free bias']
t=['| Method | Edits q1 | Edits q2 | Gain q1 | Gain q2 | Break q1 | Break q2 |','|---|---:|---:|---:|---:|---:|---:|']
h=['| Evaluation | q | Same | Rotation | Mixed | Rotation break (%) | Mixed break (%) |','|---|---:|---:|---:|---:|---:|---:|']
with open('summary.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['method','q','blocks','repairs','same_gain_pp','rotation_gain_pp','mixed_gain_pp','same_break_pct','rotation_break_pct','mixed_break_pct'])
    for m,n in zip(methods,names):
        x=[]
        for q in ['1','2']:
            sub=lambda r:[v for v in r if v['method']==m and v['q']==q]
            mean=lambda ds,k:statistics.mean(float(v[k]) for v in sub(ds))
            count=sum(int(s['repair']) for s in sub(a))
            vals=[mean(a,'gain_pp'),mean(a,'rotated_gain_pp'),mean(b,'gain_pp'),mean(a,'break_pct'),mean(a,'rotated_break_pct'),mean(b,'break_pct')]
            wr.writerow([m,q,len(sub(a)),count]+vals)
            x.append([f'{count}/{len(sub(a))}',f'{vals[0]:.3f}',f'{vals[3]:.3f}'])
            h.append('| '+' | '.join([n,q]+[f'{v:.3f}' for v in vals[:3]+vals[4:]])+' |')
        t.append('| '+' | '.join([n]+[j for pair in zip(*x) for j in pair])+' |')
s=Path('manuscript.txt').read_text(encoding='utf8').replace('[TABLE]','\n'.join(t)).replace('[CHART]','\n'.join(h))
Path('report.md').write_text(s,encoding='utf8')
