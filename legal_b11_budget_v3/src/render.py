from tables import *
import base64,subprocess,html
from markdown_it import MarkdownIt
import card,plots,poster,documents,paper
css="""
*{box-sizing:border-box}
body{margin:0;background:#e4edef;font:15px/1.54 'Liberation Sans','Droid Sans Fallback',sans-serif;color:#203d52;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact}
section{display:block;width:210mm;height:297mm;margin:24px auto;padding:15mm 16mm 16mm;background:#fff;position:relative;break-after:page}
section:last-of-type{break-after:auto}
header,footer{display:flex;justify-content:space-between;font-size:11px;letter-spacing:.07em;color:#476272}
header{border-top:4px solid #006e67;padding:7px 0 13px}header b{color:#006e67}
footer{position:absolute;bottom:9mm;left:16mm;right:16mm;border-top:1px solid #bed0d6;padding-top:6px}
main{display:flow-root}
h1,h2{font-family:'Liberation Sans','Droid Sans Fallback',sans-serif;line-height:1.23;color:#123248}
h1{font-size:1.9em;margin:.12em 0 .6em}
h2{font-size:1.26em;color:#006e67;margin:1em 0 .38em}
p{margin:.6em 0}li{margin:.55em 0} a{color:#006e67}
table{border-collapse:collapse;width:100%;font-size:.89em;margin:.7em 0}
td,th{text-align:left;padding:.32em .53em;border-bottom:1px solid #c9d9de}
th{color:#fff;background:#16364a}tbody tr:nth-child(even){background:#eff6f7}
img{display:block;width:94%;margin:1em auto;max-height:60mm;object-fit:contain}
.en main{font-family:'Liberation Serif',serif;line-height:1.38}
.en main table{font-family:'Liberation Sans',sans-serif}
.en main td,.en main th{padding:.23em .5em}
@page{size:A4;margin:0}
@media print{body{background:#fff}section{margin:0}}
"""
def render(page,name,lang):
    md=MarkdownIt().enable('table')
    docs=(R/(name+'.md')).read_text().split('\n---\n')
    parts=[]
    for i,d in enumerate(docs,1):
        body=md.render(d)
        def embed(m):
            p=R/m[1];return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
        body=re.sub('src="(figures/[^"]+png)"',embed,body)
        parts.append(f'<section id="p{i}"><header><b>CUHK-SZ　 /　 NLP 2026　 /　 B11</b><span>CHINESE LEGAL LANGUAGE MODELS</span></header><main>{body}</main><footer><span>QWEN3.5　 /　 EQUAL GPU TIME　 /　 B11</span><b>{i:02d}　 /　 {len(docs):02d}</b></footer></section>')
    doc=f'<!doctype html><html lang="{lang}"><meta charset="utf-8"><title>{name}</title><style>{css}</style><body class="{lang}">'+''.join(parts)+'</body></html>'
    page.set_content(doc);page.emulate_media(media='print')
    sizes=page.evaluate("""() => Array.from(document.querySelectorAll('section')).map(s=>{
     const m=s.querySelector('main'), foot=s.querySelector('footer');
     let size=document.body.className=='en'?17:15.9,gap=0;
     do {m.style.fontSize=size.toFixed(1)+'px'; gap=foot.getBoundingClientRect().top-m.getBoundingClientRect().bottom;
     if(gap>=17 && m.scrollWidth<=m.clientWidth+1)break; size-=.1}while(size>10);
     return [s.id,m.style.fontSize,Math.round(gap),m.scrollWidth-m.clientWidth]})""")
    assert all(gap>=10 and over<=1 for _,_,gap,over in sizes),sizes
    styles=''.join(f'#{i} main{{font-size:{size}}}' for i,size,gap,over in sizes)
    save(R/(name+'.html'),doc.replace('</style>',styles+'</style>'))
    f=R/(name+'.pdf')
    page.pdf(path=str(f),prefer_css_page_size=True,print_background=True,outline=True,tagged=True)
    pages=int(re.search(r'Pages:\s+(\d+)',subprocess.check_output(['pdfinfo',str(f)],text=True))[1])
    assert pages==len(docs) and (lang!="en" or pages<=6 or (pages==7 and docs[-1].strip().startswith("# References")))
    return sizes
def main():
    if not (T/'historical_json.csv').exists():
        import legacy
        legacy.legacy()
    card.main();plots.main()
    if len(records('main'))==21:poster.main()
    state=documents.documents();paper.paper(state)
    sys.path.insert(0,str(V/'deps/browser'))
    if (V/'cache/browser').exists():os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(V/'cache/browser')
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--disable-background-networking','--disable-gpu'])
        page=browser.new_page();page.route('**/*',lambda route:route.abort())
        result={name:render(page,name,lang) for name,lang in [('report_zh','zh'),('paper_en','en')]}
        browser.close()
    save(R/'layout_checks.json',result);print(result)
if __name__=='__main__':main()
