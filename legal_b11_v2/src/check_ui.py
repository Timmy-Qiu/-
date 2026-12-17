"""Check offline dashboard filters, browser errors and network isolation."""
import json,os,sys
from pathlib import Path
w=Path(os.environ['W']);sys.path.insert(0,str(w/'deps/browser'))
os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(w/'cache/browser')
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--disable-background-networking'])
    pg=browser.new_page(viewport={'width':1200,'height':900});errors=[];external=[]
    pg.on('pageerror',lambda e:errors.append(str(e)))
    pg.on('request',lambda r:external.append(r.url) if r.url.startswith(('https://','http://')) else None)
    pg.goto((w/'reports/dashboard.html').as_uri(),wait_until='load')
    n=pg.locator('tbody tr').count();checked={}
    for field in ['scale','stage','task','condition']:
        select=pg.locator('#'+field);options=select.locator('option').all_text_contents();assert len(options)>1
        select.select_option(index=1);after=pg.locator('tbody tr').count();assert 0<after<=n
        checked[field]=after;select.select_option(index=0)
    assert pg.locator('tbody tr').count()==n and not errors and not external
    panel=w/'results/full_dev_panel.csv'
    full_rows=None
    if panel.exists():
        import csv
        with panel.open() as f: expected=list(csv.DictReader(f))
        pg.locator('#task').select_option(label='STARD 完整开发集')
        actual=pg.locator('tbody tr').all_inner_texts()
        assert len(actual)==len(expected) and all(r.split('\t')[-1]=='64' for r in actual)
        full_rows=len(actual);pg.locator('#task').select_option(index=0)
    pg.screenshot(path=str(w/'reports/dashboard_preview.png'));browser.close()
    (w/'reports/dashboard_check.json').write_text(json.dumps(dict(rows=n,full_development_rows=full_rows,filters=checked,js_errors=errors,external_requests=external),indent=2))
