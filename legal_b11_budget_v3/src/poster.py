"""Editable B11 poster using the supplied A2 template's page, crest, bands and panel styles."""
from tables import W,R,records,sys
from credits import author
from pathlib import Path
import io
sys.path.append(str(W/'deps'))
from pptx import Presentation
from pptx.util import Mm,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE,MSO_ANCHOR,PP_ALIGN
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm

INK='241931'
MUTED='5F5269'
VIOLET='7030A0'
PLUM='502076'
ORANGE='9B4C07'
AMBER='DD8825'
TEAL='117870'
PINK='AE3453'
LILAC='F1EAF8'
CREAM='FFF6DC'
WASH='F7F5F9'
LINE='D9CFDF'
WHITE='FFFFFF'

def main():
    ref=W.parent/'Poster_LLM.pptx'
    if not ref.exists():ref=W/'tmp/templates/poster.pptx'
    template=Presentation(ref)
    assert (template.slide_width.mm,template.slide_height.mm)==(420,594)
    sample=template.slides[0].shapes
    # Read actual fills and outlines. Start clean so no sample QR codes or notes survive.
    purple=str(sample[2].fill.fore_color.rgb)
    yellow=str(sample[9].fill.fore_color.rgb)
    border=str(sample[10].line.color.rgb)
    pres=Presentation()
    pres.slide_width=template.slide_width
    pres.slide_height=template.slide_height
    slide=pres.slides.add_slide(pres.slide_layouts[6])
    owner=author()
    title='One GPU Hour for Chinese Law'
    pres.core_properties.title=title
    pres.core_properties.author=owner['en']
    pdf=Canvas(str(R/'poster.pdf'),pagesize=(420*mm,594*mm))
    pdf.setTitle(title)
    pdf.setAuthor(owner['en'])
    lib=Path('/usr/share/fonts/truetype/liberation')
    fonts={'reg':('Arial',lib/'LiberationSans-Regular.ttf'),
           'bold':('Arial',lib/'LiberationSans-Bold.ttf'),
           'italic':('Arial',lib/'LiberationSans-BoldItalic.ttf'),
           'body':('Times New Roman',lib/'LiberationSerif-Regular.ttf'),
           'zh':('Droid Sans Fallback',Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'))}
    for style,(_,file) in fonts.items():pdfmetrics.registerFont(TTFont(style,str(file)))
    def color(v):return HexColor('#'+v)
    def rect(x,y,w,h,fill,stroke=None):
        assert w>0 and h>0 and x>=-.01 and x+w<=420.01 and y+h<=594.01
        shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Mm(x),Mm(y),Mm(w),Mm(h))
        shape.shadow.inherit=False
        shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(fill)
        pdf.setFillColor(color(fill))
        if stroke:
            shape.line.color.rgb=RGBColor.from_string(stroke);shape.line.width=Pt(1.75)
            pdf.setStrokeColor(color(stroke));pdf.setLineWidth(1.75)
        else:shape.line.fill.background()
        pdf.rect(x*mm,(594-y-h)*mm,w*mm,h*mm,stroke=bool(stroke),fill=1)
    def text(x,y,w,msg,sz=18,style='reg',col=INK,align='left',limit=1):
        # y is the top of a line box. Explicit lines keep the PPTX and PDF in sync.
        def width(s):return pdfmetrics.stringWidth(s,style,sz)/mm
        lines=[]
        for part in str(msg).split('\n'):
            line=''
            for word in part.split():
                nxt=(line+' '+word).strip()
                if line and width(nxt)>w-.8:lines.append(line);line=word
                else:line=nxt
            lines.append(line)
        step=sz*1.19/mm
        assert len(lines)<=limit and max(map(width,lines))<w,(msg,lines,limit,max(map(width,lines)),w)
        box=slide.shapes.add_textbox(Mm(x),Mm(y),Mm(w),Mm(step*len(lines)+.4))
        box.name=lines[0][:64]
        frame=box.text_frame;frame.clear();frame.auto_size=MSO_AUTO_SIZE.NONE
        frame.margin_top=frame.margin_left=frame.margin_right=frame.margin_bottom=0
        frame.vertical_anchor=MSO_ANCHOR.TOP;frame.word_wrap=False
        for j,line in enumerate(lines):
            p=frame.paragraphs[0] if not j else frame.add_paragraph()
            p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[align]
            p.line_spacing=Pt(sz*1.19);p.space_before=p.space_after=Pt(0)
            r=p.add_run();r.text=line
            r.font.name=fonts[style][0];r.font.size=Pt(sz)
            r.font.bold=style in ('bold','italic');r.font.italic=style=='italic'
            r.font.color.rgb=RGBColor.from_string(col)
            pdf.setFont(style,sz);pdf.setFillColor(color(col))
            offset=(w-width(line))*{'left':0,'right':1,'center':.5}[align]
            pdf.drawString((x+offset)*mm,(594-y-step*j)*mm-sz*.93,line)
        return y+len(lines)*step
    def center(x,cy,w,msg,size=18,face='bold',col=INK):
        return text(x,cy-size*1.19/mm/2,w,msg,size,face,col,'center')
    def prose(x,y,w,msg,limit=3,sz=20):
        return text(x,y,w,msg,sz,'body',INK,'left',limit)
    def rule(x,y,w):rect(x,y,w,.35,LINE)
    def block(x,y,w,end,label):
        rect(x,y,w,17.7,yellow)
        center(x,y+8.85,w,label,24,'bold',ORANGE)
        rect(x,y+21.8,w,end-y-21.8,WHITE,border)
    def group(start,name):
        shapes=list(slide.shapes)[start:]
        grp=slide.shapes.add_group_shape(shapes)
        grp.name=name
        return len(slide.shapes)
    # The PowerPoint picture crop is preserved on both media.
    orig=sample[32];blob=orig.image.blob
    x,y,w,h=orig.left.mm,.1,orig.width.mm,orig.height.mm
    logo=slide.shapes.add_picture(io.BytesIO(blob),Mm(x),Mm(y),width=Mm(w),height=Mm(h))
    for attr in ('crop_top','crop_bottom','crop_left','crop_right'):setattr(logo,attr,getattr(orig,attr))
    iw=w/(1-logo.crop_left-logo.crop_right);ih=h/(1-logo.crop_top-logo.crop_bottom)
    pdf.saveState()
    clip=pdf.beginPath();clip.rect(x*mm,(594-y-h)*mm,w*mm,h*mm);pdf.clipPath(clip,stroke=0)
    pdf.drawImage(ImageReader(io.BytesIO(blob)),(x-logo.crop_left*iw)*mm,(594-y-h-logo.crop_bottom*ih)*mm,iw*mm,ih*mm,mask='auto')
    pdf.restoreState()
    rect(110,3,310,10.2,purple)
    center(110,8.1,310,'Natural Language Processing   /   Fall 2026   /   B11',20,'italic',WHITE)
    center(4,29,412,title,48,'bold',INK)
    center(6,46.4,408,'Retrieval helped the smallest Qwen3.5 model and hurt the largest.',26,'reg',PLUM)
    info=owner['en']+'   ·   '+owner['student_id']+'   ·   Individual project'
    info_width=pdfmetrics.stringWidth(' '.join(info.split()),'bold',20)/mm
    left=(420-26-info_width)/2
    center(left,62,22,owner['zh'],20,'zh')
    text(left+26,62-20*1.19/mm/2,info_width+3,info,20,'bold',MUTED)
    rect(0,73.5,352,1.7,'D4D4D4');rect(352,73.5,68,1.7,purple)
    rect(0,585,156,9,'7F7F7F');rect(156,585,264,9,purple)
    center(0,589.5,156,'B11    /    Vertical language models',15,'bold',WHITE)
    center(156,589.5,264,'CUHK-Shenzhen    •    Natural Language Processing',16,'bold',WHITE)
    start=group(0,'Course header and footer')
    sizes=['0.8B','4B','27B']
    raw={(r['scale'],r['method']):r for r in records('main')}
    hit={(s,a):int(r['stard_count']) for (s,a),r in raw.items()}
    pairs={(r['scale'],r['contrast']):r for r in records('paired') if r['seed']=='7' and r['metric']=='stard'}
    fmt={r['method']:r for r in records('format_scores') if r['scale']=='4B' and r['seed']=='7'}
    post=next(r for r in records('format_paired') if (r['scale'],r['seed'],r['metric'],r['mode'],r['contrast'])==('4B','7','stard','normalized','interaction'))
    def pp(s,k):return float(pairs[s,k]['pp'])
    # Upper left. Bars preserve the 50:10 duration ratio.
    block(6,79.4,201.5,312,'Study design')
    text(13,107,188,'Three ways to spend one hour',25,'bold',PLUM)
    prose(13,121,188,'Each path had one hour on an RTX 6000D. Should we spend ten minutes on statutes, rewards or more supervised fine-tuning (SFT)?',3,19.5)
    barx=28
    for j,(a,path) in enumerate([('C',[(60,'SFT   60 min',VIOLET)]),
                                 ('D',[(10,'CPT',AMBER),(50,'SFT   50 min',VIOLET)]),
                                 ('E',[(50,'SFT   50 min',VIOLET),(10,'GRPO',TEAL)])]):
        y=152+16.5*j
        center(11,y+6.7,15,a,21)
        xpos=barx
        for duration,caption,paint in path:
            width=duration*2.87
            rect(xpos,y,width,13.4,paint)
            center(xpos,y+6.7,width,caption,17.5,'bold',WHITE if paint!=AMBER else INK)
            xpos+=width
    text(13,203,188,'Each short block costs 10 minutes.',16.5,'bold',MUTED)
    prose(13,215,188,'C and E share a 50-minute SFT checkpoint (M). D starts with continued pretraining (CPT) on statutes. GRPO scores four answers per prompt. All nine paths finished within 17 seconds of one hour.',4,19)
    rule(13,252,187)
    text(13,257,188,'Evaluation at each model size',21,'bold',PLUM)
    for j,(v,label) in enumerate([('150','STARD citation questions'),('300','CMMLU general questions'),('36','questions with missing case facts')]):
        y=271+j*13
        text(13,y,20,v,20,'bold',VIOLET,'right')
        text(38,y,162,label,18,'reg')
    start=group(start,'Study design and training budgets')
    # Upper right. Numeric matrix and forest plot.
    block(214,79.4,200,347,'Equal-time results')
    text(221,107,186,'No training path consistently won',24,'bold',PLUM)
    prose(221,120,186,'Each model had to cite one law and article. We counted exact matches on the same 150 questions using seed 7.',2,19)
    for j,row in enumerate([['Size',*'ABMCDEF']]+[[s]+[hit[s,a] for a in 'ABMCDEF'] for s in sizes]):
        y=141+j*12
        rect(221,y,186,12,PLUM if j==0 else WASH if j%2 else WHITE)
        for i,txt in enumerate(row):
            xx=221 if not i else 252+(i-1)*22.14
            emph=j and i in [4,5,6] and txt==max(row[4:7])
            if emph:rect(xx,y,22.14,12,yellow)
            center(xx,y+6,31 if i==0 else 22.14,txt,17.5,'bold' if not i or not j or emph else 'reg',WHITE if not j else PLUM if emph else INK)
    text(221,192,186,'Gold marks the highest count among C, D and E.',15.5,'reg',MUTED)
    text(221,204,186,'Replacing 10 minutes of SFT',21,'bold',PLUM)
    text(221,216,186,'Change in strict accuracy, percentage points (pp)',16,'reg',MUTED)
    xzero=315;unit=4.95
    for tick in [-10,-5,0,5]:
        xx=xzero+unit*tick
        rect(xx,228,.48 if tick==0 else .28,63,'97859E' if tick==0 else LINE)
        center(xx-7,296,14,tick,14,'reg',MUTED)
    for j,s in enumerate(sizes):
        center(219,237+j*22,24,s,16.5)
        for i,k in enumerate(['D-C','E-C']):
            y=232+j*22+i*10
            c=ORANGE if not i else TEAL
            center(243,y,18,k,14.5,'bold',c)
            v,l,h=map(float,[pairs[s,k][a] for a in ('pp','lo95','hi95')])
            rect(xzero+l*unit,y-.48,(h-l)*unit,.96,c)
            for endpoint in (l,h):rect(xzero+endpoint*unit-.22,y-1.5,.44,3,c)
            rect(xzero+v*unit-1.65,y-1.65,3.3,3.3,c)
            text(344,y-3.25,64,f'{v:+.1f}  [{l:.1f}, {h:.1f}]',15.6,'bold',c,'right')
    text(221,302,186,'Pointwise 95% intervals from 10,000 paired resamples.',15.2,'reg',MUTED)
    prose(221,313,186,'All six intervals include zero after Bonferroni correction. At 4B, GRPO gained three hits over SFT on seed 7, tied on seed 17 and lost two hits on seed 42.',4,18.3)
    start=group(start,'Citation matrix and paired effects')
    # Lower left. Diverging bars use one common origin and scale for both conditions.
    block(6,319.5,201.5,580,'When retrieval helps')
    text(13,347,188,'One retriever, opposite effects',24,'bold',PLUM)
    prose(13,361,188,'A is the base model. B adds the top three statute passages from BGE-M3. F uses the same passages with the winner on 64 development questions. From smallest to largest, the winners were D, C and C.',4,19)
    for x,txt,c in [(14,'Base   B − A',VIOLET),(92,'Trained   F − winner',TEAL)]:
        rect(x,400,6,6,c)
        text(x+9,399.2,96,txt,16.2,'bold',c)
    origin=113;unit=2.81
    for tick in [-20,-10,0,10,20]:
        xx=origin+unit*tick
        rect(xx,412,.5 if not tick else .2,79,'97859E' if not tick else LINE)
        center(xx-8,496,16,tick,14,'reg',MUTED)
    for j,s in enumerate(sizes):
        y=413+j*27
        center(11,y+11.3,26,s,19.5)
        for i,k in enumerate(['B-A','F-winner']):
            v=pp(s,k);c=VIOLET if not i else TEAL
            yc=y+i*12
            end=origin+v*unit
            rect(min(origin,end),yc,abs(v)*unit,10,c)
            inside=abs(v)>9
            xpos=(end-26 if v>=0 else end+2) if inside else (end+2 if v>=0 else end-26)
            align='right' if (v>=0)==inside else 'left'
            text(xpos,yc+1,24,f'{v:+.1f}',18,'bold',WHITE if inside else c,align)
    center(13,505,187,'Change in strict citation accuracy (pp)',15,'reg',MUTED)
    text(13,515,188,'Why did 27B lose 25 hits?',21,'bold',PLUM)
    prose(13,528,188,'A retrieved heading matched a labeled article on 52 questions. Compare 27B hits before and after retrieval.',3,18.5)
    for j,(label,hits) in enumerate([('Match   /   52 questions','29  →  46'),('No match   /   98 questions','44  →  2')]):
        x=13+95*j
        rect(x,554,92,19,LILAC if not j else CREAM)
        center(x,559.2,92,label,14.3,'bold',MUTED)
        center(x,567.8,92,hits,21,'bold',PLUM if not j else ORANGE)
    start=group(start,'Base and trained retrieval changes')
    # Lower right. Separate the strict endpoint from the post hoc diagnostics.
    block(214,354,200,580,'Scoring and reliability')
    text(221,381,186,'Does 4B know more law after SFT?',23,'bold',PLUM)
    prose(221,394,186,'We rescored the same answers, ignoring whitespace and trailing periods. The apparent gain disappeared.',2,19)
    for j,(label,k) in enumerate([('Strict scoring','stard_strict'),('Normalized','stard_normalized')]):
        x=221+j*95
        rect(x,415,91,34,LILAC if not j else CREAM)
        center(x,422,91,label,16,'bold',MUTED)
        center(x,434.5,91,fmt['A'][k]+'  →  '+fmt['C'][k],29,'bold',PLUM if not j else ORANGE)
        center(x,444,91,'Base to SFT   /   150 items',13.3,'reg',MUTED)
    prose(221,454,186,f"Retrieval cost the trained model 18 hits under both rules. The gap in retrieval gains (trained minus base) narrowed from −14.00 to {float(post['pp']):+.2f} pp after normalization. The 95% interval spans zero (−7.33 to +6.00).",4,18.5)
    text(221,490,186,'What else changed?',21,'bold',PLUM)
    prose(221,502,186,'On CMMLU, 4B SFT lost 17 strict hits, or nine when explanations with one distinct option were allowed.',2,18.3)
    prose(221,523,186,'At 0.8B, Codex and DeepSeek Flash both flagged invented facts in 22 of 36 SFT answers. Codex counted 25 after review. No humans rated the answers.',3,18.3)
    rule(221,551,186)
    text(221,555,186,'Limits',16,'bold',PLUM)
    text(221,563,186,'We used previously examined tests and one retriever. The heading and formatting checks were post hoc.',15.5,'reg',MUTED,'left',2)
    group(start,'Format sensitivity and limitations')
    pdf.showPage()
    pdf.save()
    pres.save(R/'poster.pptx')

if __name__=='__main__':main()

