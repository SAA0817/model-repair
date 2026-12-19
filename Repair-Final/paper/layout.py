"""Build the paper from its text and measured data on a local Windows host."""
from pathlib import Path
import csv, math, json, re, sys, argparse
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from pypdf import PdfReader
P=Path(__file__).resolve().parent
D=P.parent; R=D/'results'; Q=D/'qa'
for f,n in [('G','georgia'),('B','georgiab'),('I','georgiai'),('A','arial'),('H','arialbd')]:
    fm.registerFont(TTFont(f,'C:/Windows/Fonts/'+n+'.ttf'))
fm.registerFontFamily('G',normal='G',bold='B',italic='I',boldItalic='B')
fm.registerFontFamily('A',normal='A',bold='H',italic='A',boldItalic='H')
navy='#142e46';teal='#006a66';muted='#465e70';rust='#a14a23';pale='#e9f3f2'
light='#f1f5f7';rule='#c5d4db';white='#ffffff'
def text(x,y,s,f='A',size=10,c=navy,align='l'):
    doc.setFillColor(color(c));doc.setFont(f,size)
    getattr(doc,{'l':'drawString','r':'drawRightString','c':'drawCentredString'}[align])(x,792-y,str(s))
def line(x,y,u,v,c=rule,w=.6):
    doc.setStrokeColor(color(c));doc.setLineWidth(w);doc.line(x,792-y,u,792-v)
def box(x,y,w,h,c):
    doc.setFillColor(color(c));doc.rect(x,792-y-h,w,h,stroke=0,fill=1)
def rows(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def fmt(x,d=3,sign=True):
    x=float(x);x=0 if abs(x)<.5*10**(-d) else x
    return (('+' if sign and x>0 else '')+f'{x:.{d}f}').replace('-','−')
TABLES={}
def grid(y,head,body,widths,align=None,h=19,size=9.1,emph=None,marks=None):
    assert sum(widths)==504 and len(widths)==len(head)
    TABLES[CURRENT]=dict(head=head,body=body,widths=widths,align=align or ['l']+['r']*(len(head)-1),height=h,size=size,emph=sorted(emph or []))
    al=align or ['l']+['r']*(len(head)-1)
    for i,record in enumerate([head]+body):
        assert len(record)==len(widths)
        hi=emph and i in emph
        bg=navy if i==0 else pale if hi else light if i%2 else white
        box(54,y,504,h,bg)
        if marks and i in marks:line(54,y,558,y,rule,.7)
        x=54
        for j,(v,w) in enumerate(zip(record,widths)):
            font='H' if not i or hi or j==0 else 'A'
            s=size if i else min(size,8.75)
            while fm.stringWidth(str(v),font,s)>w-10:s-=.1
            if s<8.05:raise ValueError((v,w,s))
            text(x+{'l':6,'r':w-6,'c':w/2}[al[j]],y+h/2+s*.345,str(v),font,s,white if not i else teal if hi else navy,al[j])
            x+=w
        y+=h
    line(54,y,558,y,teal,.8)
    return y+4
def data(y):
    body=[['Train','1,551','All contexts','Scaling and initial heads'],
     ['Feedback pool','551','Four repair contexts','Find mistakes and draw four'],
     ['Reference','182','Four repair contexts','Penalize changing predictions'],
     ['Development','182','Four repair contexts','Choose an edit or keep the head'],
     ['Seen test','197','Four repair contexts','Measure within-context generalization'],
     ['Transfer test','359','183 bed, 176 car','Measure transfer beyond repair data'],
     ['Non-target test','866','Other','Count fixes and new errors']]
    return grid(y,['Split','Images','Environments','Use'],body,[98,53,121,232],['l','r','l','l'],17.7,9.05,{6},{5})
def loss(y):
    box(54,y,504,30,pale)
    text(306,y+19.4,'T(d)  +  λ · mean KL  +  0.01 ( ||U||² + ||v||² )','B',11.55,teal,'c')
    return y+35
def mark(x,v,j,r=3):
    c=[navy,rust,teal][j];doc.setFillColor(color(c))
    if j==0:box(x-r,v-r,2*r,2*r,c)
    elif j==1:doc.circle(x,792-v,r+.3,fill=1,stroke=0)
    else:
        t=doc.beginPath();t.moveTo(x,792-v+r*1.25);t.lineTo(x+r*1.2,792-v-r);t.lineTo(x-r*1.2,792-v-r);t.close();doc.drawPath(t,fill=1,stroke=0)
def history(y):
    hist=rows(D.parent/'Model-Repair-Review/analysis/summary.csv')
    titles=['Dense, free bias','Dense, fixed bias','Sparse, pooled','Sparse, worst context','Visual, free bias']
    for j,(x,s) in enumerate([(62,'Same images'),(201,'Context held out'),(365,'Mixed folds')]):
        mark(x,y+6,j);text(x+10,y+9,s,'H',9,[navy,rust,teal][j])
    y+=30
    for q in (1,2):
        x0=191+188*(q-1)
        text(x0+78,y,'One feedback context' if q==1 else 'Two feedback contexts','H',9.5,navy,'c')
        def xp(v):return x0+(v+.8)*75
        for tick in [-.5,0,.5,1.0]:
            x=xp(tick);line(x,y+7,x,y+110,muted if tick==0 else rule,.9 if tick==0 else .5)
            text(x,y+122,fmt(tick,1,False) if tick else '0','A',8.4,muted,'c')
        for i,r in enumerate([r for r in hist if int(r['q'])==q]):
            v=y+18+i*20.5
            if q==1:text(54,v+3,titles[i],'A',9.3)
            vals=[xp(float(r[k])) for k in ['same_gain_pp','rotation_gain_pp','mixed_gain_pp']]
            line(min(vals),v,max(vals),v,'#93aeb6',.8)
            for j,x in enumerate(vals):mark(x,v+(j-1)*4,j,2.75)
    return y+129
def refs(y):
    refs=json.loads((P/'references.json').read_text(encoding='utf-8-sig'))
    for i,(authors,title,venue,url) in enumerate(refs,1):
        y0=y
        text(54,y+12,f'[{i}]','H',11,teal)
        p=Paragraph('<link color="'+teal+'" href="'+url+'">'+escape(title)+'</link>',ParagraphStyle('title',fontName='H',fontSize=11.25,leading=14.8))
        _,h=p.wrap(468,100);p.drawOn(doc,85,792-y-h);y+=h+4
        p=Paragraph(escape(authors.rstrip('.')+'. '+venue+'.'),ParagraphStyle('a',fontName='G',fontSize=10.35,leading=14.1,textColor=color(navy)))
        _,h=p.wrap(468,100);p.drawOn(doc,85,792-y-h);y+=h+12
        if i!=len(refs):line(85,y,558,y,rule)
        y+=13
    return y
def prose(s,y,page,scale,draw=True):
    f,size,ld,c,gap='G',10.85,15.5,navy,9.2
    if s.startswith('# '):f,size,ld,gap='B',23,28.7,9
    elif s.startswith('## '):f,size,ld,c,gap='H',16.5,20.2,navy,9
    elif s.startswith('### '):f,size,ld,c,gap='H',12.35,15.1,teal,6.5;y+=3
    elif s.startswith('@by '):f,size,ld,c,gap='A',9.75,13,muted,16
    elif s.startswith('@title '):f,size,ld,c,gap='H',10.4,13.5,navy,6;y+=4
    elif s.startswith('@cap '):f,size,ld,c,gap='A',9.45,12.3,muted,11
    elif s.startswith('@key '):f,size,ld,c,gap='B',11.2,15.6,teal,10
    if not s.startswith(('#','@')) and page==1 and y<230:
        f='G'
    s=re.sub(r'^(#+|@by|@title|@cap|@key) ','',s)
    src=escape(s)
    ld*=scale;gap*=scale
    sty=ParagraphStyle('body',fontName=f,fontSize=size,leading=ld,textColor=color(c),splitLongWords=False)
    p=Paragraph(src,sty)
    _,h=p.wrap(504,1000)
    if draw:p.drawOn(doc,54,792-y-h)
    return y+h+gap
labels=['RESEARCH QUESTION','DATA AND FEEDBACK','REPAIR METHODS','DEVELOPMENT AUDIT','MAIN RESULTS','TRANSFER AND DAMAGE','SENSITIVITY','CONCLUSION','REFERENCES']
def article(markdown,out,scales=None,qa=True):
    global doc,CURRENT
    title=markdown.splitlines()[0][2:]
    doc=Canvas(str(out),pagesize=(612,792),invariant=1,pageCompression=1)
    doc.setTitle(title);doc.setAuthor('Junqi Mao');doc.setSubject('CSCI-GA 3033 Honors Machine Learning, Fall 2026')
    doc.setCreator('ReportLab')
    doc.setKeywords('MetaShift, concept editing, model repair, group robustness')
    parts=markdown.strip().split('\n---\n')
    pos=[];heights=[]
    for page,body in enumerate(parts,1):
        tag=labels[page-1]
        doc.bookmarkPage('p'+str(page))
        doc.addOutlineEntry(tag.title(),'p'+str(page),level=0)
        text(54,35,'HONORS MACHINE LEARNING     /     MODEL REPAIR','H',8.65,teal)
        text(558,35,tag,'H',8.65,muted,'r')
        line(54,45,558,45,teal,1.1)
        y=59
        for s in body.strip().split('\n\n'):
            s=s.strip()
            if not s:continue
            if s in inserts:
                CURRENT=s;top=y;y=inserts[s](y);pos.append([page,top,y,s])
            else:
                assert not s.startswith('['),s
                y=prose(s,y,page,(scales or {}).get(page,1))
        line(54,747,558,747,rule)
        text(54,765,'Junqi Mao    /    MetaShift cats and dogs','A',8.85,muted)
        text(558,765,f'{page}   /   9','H',9.0,teal,'r')
        print('page',page,'bottom',round(y,1))
        heights.append(y)
        doc.showPage()
    doc.save()
    if qa:
        (Q/'tables.json').write_text(json.dumps(TABLES,indent=2,ensure_ascii=False),encoding='utf-8')
        assert len(parts)==9 and max(heights)<744 and '{{' not in markdown
        pdf=PdfReader(out)
        assert len(pdf.pages)==9
        assert len({a.get_object()['/A']['/URI'] for a in pdf.pages[-1].get('/Annots',[]) if '/A' in a.get_object()})==9
        assert 'AI assistance' in pdf.pages[7].extract_text()
        assert 'References' in pdf.pages[8].extract_text()
        (Q/'layout.json').write_text(json.dumps({'positions':pos,'bottom':heights,'pages':len(parts)},indent=2),encoding='utf-8')
    return heights
def primary(y):
    a=rows(R/'primary.csv')
    bound=max(abs(float(t[k])) for t in a for k in ['lo_pp','hi_pp','bed_pp','car_pp'])
    span=next(x for x in [.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,1,1.2,1.5,2,2.5,3,4,5,10,20,50,100] if x>=bound*1.025)
    xp=lambda v:284+float(v)*108/span
    for x,j,title in [(59,0,'Mean and 97.5% interval'),(228,1,'Bed'),(295,2,'Car')]:
        mark(x,y+6,j,2.9);text(x+9,y+9,title,'H',9,[navy,rust,teal][j])
    text(553,y+9,'Mean [lower, upper]','H',9,muted,'r')
    y+=17
    for q in [-1,-.5,0,.5,1]:
        x=xp(q*span);line(x,y,x,y+75,muted if q==0 else rule,1 if q==0 else .5)
        text(x,y+87,'0' if q==0 else f'{q*span:g}'.replace('-','−'),'A',8.35,muted,'c')
    for i,t in enumerate(a):
        yc=y+i*37+18
        text(54,yc-2,'Coverage' if i==0 else 'Column choice','H',10,navy)
        text(54,yc+10,'Pair vs. singletons' if i==0 else 'Greedy vs. random','A',8.8,muted)
        lo,hi=xp(t['lo_pp']),xp(t['hi_pp'])
        line(lo,yc,hi,yc,navy,1.3);line(lo,yc-3,lo,yc+3,navy,1);line(hi,yc-3,hi,yc+3,navy,1)
        mark(xp(t['transfer_pp']),yc,0,3.25)
        mark(xp(t['bed_pp']),yc-8.4,1,2.9);mark(xp(t['car_pp']),yc+8.4,2,3.05)
        s=fmt(t['transfer_pp'])+'  ['+fmt(t['lo_pp'])+', '+fmt(t['hi_pp'])+']'
        text(553,yc+3,s,'H',9.4,navy,'r')
    return y+94
def pairs(y):
    a=rows(R/'primary_by_pair.csv')
    body=[]
    for t,u in zip(a[:6],a[6:]):
        assert t['pair']==u['pair']
        body.append([t['pair'].replace('+',' + ').capitalize()]+[fmt(v[k]) for v in [t,u] for k in ['bed_pp','car_pp','transfer_pp']])
    return grid(y,['Feedback pair','A · Bed','A · Car','A · Mean','B · Bed','B · Car','B · Mean'],body,[136,58,59,67,58,59,67],h=17.8,size=9.1)
polnames={'dense':'Dense, free','fixed':'Dense, fixed','sparse':'Greedy','worst':'Worst','visual':'Visual','random':'Random'}
def methods(y):
    groups=rows(R/'methods.csv')
    body=[]
    for v in groups:
        body.append([polnames[v['policy']],v['q'],v['edits']+'/'+v['runs']]+[fmt(v[k],2) for k in ['dev_macro_gain_pp','seen_pp','bed_pp','car_pp','transfer_pp','other_pp']]+[fmt(v['other_break_pct'],2,False),fmt(v['minimum_pp'],2)])
    return grid(y,['Method','q','Edits','Dev','Seen','Bed','Car','Transfer','Other','Break','Min'],body,[82,19,57,41,40,42,42,53,42,43,43],
        ['l','c','r']+['r']*8,h=18.4,size=8.95,emph={3,9},marks={7})
def stability(y):
    data=rows(D/'diagnostics/descriptive.csv')
    sel=['coverage_sparse','sparse_minus_random','worst_minus_sparse','sparse_minus_dense','sparse_minus_fixed','sparse_minus_visual']
    names=['A   Coverage','B   Column choice','Worst − greedy','Greedy − dense, free','Greedy − dense, fixed','Greedy − visual']
    heat=[]
    for s,n in zip(sel,names):
        row=next(t for t in data if t['measure']=='transfer' and t['contrast']==s)
        span=lambda k:'['+fmt(row[k+'_min'])+', '+fmt(row[k+'_max'])+']'
        heat.append([n,fmt(row['mean']),span('seed'),span('draw'),span('pair')])
    return grid(y,['Comparison','Mean','10 initializations','5 draw labels','6 feedback pairs'],heat,[132,59,104,104,105],h=18.5,size=9.15,marks={3})
def active(y):
    a=rows(D/'diagnostics/edits.csv')
    v=[u for u in a if u['q']=='2']
    body=[]
    for t in v:
        body.append([polnames[t['policy']],t['active']+'/'+t['n'],t['positive'],t['zero'],t['negative'],t['other_break_gt1'],fmt(t['mean_net_feedback_fixes'],2)])
    return grid(y,['Method','Edits','Better','Tied','Worse','Break > 1%','Net fixes / 4'],body,[98,65,55,52,55,85,94],h=17.5,size=9.1,emph={3})
inserts={'[DATA]':data,'[HISTORY]':history,'[LOSS]':loss,'[PRIMARY]':primary,'[PAIRS]':pairs,'[METHODS]':methods,'[SENSITIVITY]':stability,'[ACTIVE]':active,'[REFERENCES]':refs}
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--preview',action='store_true')
    args.add_argument('--target',default='Junqi_Mao_Model_Repair_Final.pdf')
    args.add_argument('--scales',default='{"1":1.03,"2":1.02,"3":0.975,"4":1.02,"5":0.977,"6":0.965,"7":0.97,"8":1}')
    a=args.parse_args()
    scales={int(k):v for k,v in json.loads(a.scales).items()}
    src=(P/'report.md').read_text(encoding='utf-8-sig')
    file=Q/'proof.pdf' if a.preview else D/'output'/'pdf'/a.target
    file.parent.mkdir(parents=True,exist_ok=True)
    article(src,file,scales=scales,qa=not a.preview)
