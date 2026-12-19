"""Native Word tables and editable manuscript. The two charts reuse the vector PDF layout."""
import json,sys,math,re,subprocess
from pathlib import Path
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
P=Path(__file__).resolve().parent;D=P.parent;Q=D/'qa'
PDF=D/'output/pdf/Junqi_Mao_Model_Repair_Final.pdf'
word=D/'output/docx/Junqi_Mao_Model_Repair_Final.docx'
word.parent.mkdir(parents=True,exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
tables=read(Q/'tables.json')
positions={k:(n,y,z) for n,y,z,k in read(Q/'layout.json')['positions']}
navy='142E46';teal='006A66';muted='465E70';white='FFFFFF'
doc=Document()
section=doc.sections[0];section.page_width=Pt(612);section.page_height=Pt(792)
section.left_margin=section.right_margin=Pt(54)
section.top_margin=Pt(57);section.bottom_margin=Pt(54)
section.header_distance=Pt(26);section.footer_distance=Pt(24)
doc.core_properties.author='Junqi Mao'
doc.core_properties.title='When Does Explanation-Guided Model Repair Generalize Across Environments?'
doc.core_properties.subject='CSCI-GA 3033 Honors Machine Learning, Fall 2026'
def font(r,f='Georgia',size=10.5,b=False,c=navy):
    r.font.name=f;r.font.size=Pt(size);r.bold=b;r.font.color.rgb=RGBColor.from_string(c)
    return r
def fmt(p,lead=14.65,before=0,after=7,align='l'):
    q=p.paragraph_format;q.space_before=Pt(before);q.space_after=Pt(after);q.line_spacing=Pt(lead)
    q.widow_control=False
    p.alignment={'c':WD_ALIGN_PARAGRAPH.CENTER,'r':WD_ALIGN_PARAGRAPH.RIGHT,'l':WD_ALIGN_PARAGRAPH.LEFT}[align]
    return p
def field(p,k):
    elem=OxmlElement('w:fldSimple');elem.set(qn('w:instr'),k);p._p.append(elem)
def shade(c,fill):
    tc=c._tc.get_or_add_tcPr()
    a=OxmlElement('w:shd');a.set(qn('w:fill'),fill);tc.append(a)
for h,t in [(section.header,'HONORS MACHINE LEARNING     /     MODEL REPAIR'),(section.footer,'Junqi Mao    /    MetaShift cats and dogs')]:
    p=fmt(h.paragraphs[0],12,0,0)
    p.paragraph_format.tab_stops.add_tab_stop(Pt(502),WD_TAB_ALIGNMENT.RIGHT)
    font(p.add_run(t+'\t'),'Arial',8.5,False,muted)
    if h==section.header: font(p.add_run('FALL 2026'),'Arial',8.5,True,teal)
    else:field(p,'PAGE')
def table(k):
    t=tables[k]
    grid=doc.add_table(rows=0,cols=len(t['head']))
    grid.alignment=WD_TABLE_ALIGNMENT.CENTER;grid.autofit=False
    pr=grid._tbl.tblPr
    for col,w in zip(grid.columns,t['widths']):col.width=Pt(w)
    m=OxmlElement('w:tblCellMar')
    for side,amount in [('top',15),('bottom',15),('left',50),('right',50)]:
        u=OxmlElement('w:'+side);u.set(qn('w:w'),str(amount));u.set(qn('w:type'),'dxa');m.append(u)
    pr.append(m)
    for i,r in enumerate([t['head']]+t['body']):
        row=grid.add_row();row.height=Pt(t['height']-.4)
        hi=i in t['emph']
        for j,(s,cell,w) in enumerate(zip(r,row.cells,t['widths'])):
            cell.width=Pt(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade(cell,navy if not i else 'E9F3F2' if hi else 'F1F5F7' if i%2 else white)
            p=fmt(cell.paragraphs[0],11.5,0,0,t['align'][j])
            font(p.add_run(str(s)),'Arial',min(8.5 if not i else 8.85,t['size']),not i or hi or j==0,white if not i else teal if hi else navy)
def visual(token):
    page,y,z=positions[token]
    start=math.floor(y*3)-2;end=math.ceil(z*3)+2
    dest=Q/token[1:-1].lower()
    subprocess.run([sys.argv[1],'-r','216','-png','-singlefile','-f',str(page),'-l',str(page),
        '-x','156','-y',str(start),'-W','1524','-H',str(end-start),str(PDF),str(dest)],check=True)
    p=fmt(doc.add_paragraph(),(end-start)/3+3,0,1,'c')
    pic=p.add_run().add_picture(str(dest)+'.png',width=Pt(501))
    pic._inline.docPr.set('descr','Comparison of development evaluation procedures' if token=='[HISTORY]' else 'Paired estimates of transfer gains with 97.5 percent image intervals')
def references():
    for i,(author,title,venue,url) in enumerate(read(P/'references.json'),1):
        p=fmt(doc.add_paragraph(),15.5,6,3)
        p.paragraph_format.left_indent=Pt(26);p.paragraph_format.first_line_indent=Pt(-26)
        font(p.add_run(f'[{i}]   '),'Arial',10.5,True,teal)
        r=font(p.add_run(title),'Arial',10.9,True,teal)
        link=OxmlElement('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
        link.append(r._r);p._p.append(link)
        a=fmt(doc.add_paragraph(),14,0,13);a.paragraph_format.left_indent=Pt(26)
        font(a.add_run(author.rstrip('.')+'. '+venue+'.'),'Georgia',10)
def prose(s,first):
    f,size,ld,c,b,gap,style='Georgia',10.6,14.6,navy,False,7.5,'Normal'
    if s.startswith('# '):f,size,ld,gap,b,style='Georgia',21.8,27.5,9,True,'Title'
    elif s.startswith('## '):f,size,ld,c,gap,b,style='Arial',16,20,navy,8,True,'Heading 1'
    elif s.startswith('### '):f,size,ld,c,gap,b,style='Arial',12.2,15.5,teal,5.5,True,'Heading 2'
    elif s.startswith('@by '):f,size,ld,c,gap='Arial',9.35,12.5,muted,13
    elif s.startswith('@title '):f,size,ld,c,gap,b='Arial',10.25,13.5,navy,5,True
    elif s.startswith('@cap '):f,size,ld,c,gap='Arial',9.3,11.9,muted,9
    elif s.startswith('@key '):f,size,ld,c,gap,b='Georgia',11,15.4,teal,8,True
    p=fmt(doc.add_paragraph(style=style),ld,3 if s.startswith(('### ','@cap ')) else 0,gap)
    if first:p.paragraph_format.page_break_before=True
    font(p.add_run(re.sub(r'^(#+|@by|@title|@cap|@key) ','',s)),f,size,b,c)
src=(P/'report.md').read_text(encoding='utf-8-sig').strip().split('\n---\n')
assert len(src)==9
for j,part in enumerate(src):
    for i,s in enumerate(part.strip().split('\n\n')):
        s=s.strip()
        if s in tables:table(s)
        elif s in ['[HISTORY]','[PRIMARY]']:visual(s)
        elif s=='[LOSS]':
            p=fmt(doc.add_paragraph(),20,1,4,'c')
            font(p.add_run('T(d)  +  λ · mean KL  +  0.01 ( ||U||² + ||v||² )'),'Georgia',11.5,True,teal)
        elif s=='[REFERENCES]':references()
        else:prose(s,i==0 and j>0)
doc.save(word)
z=Document(word)
assert len(z.tables)==len(tables) and len(z.inline_shapes)==2 and len([v for v in z.part.rels.values() if v.reltype==RT.HYPERLINK])==9
print('Word verified',len(z.paragraphs),'paragraphs',len(z.tables),'tables',len(z.inline_shapes),'images')

