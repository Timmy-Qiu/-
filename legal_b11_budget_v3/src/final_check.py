"""Offline delivery checks in the private workspace. Run after summarize and package."""
from tables import *
import math,subprocess,zipfile
def check():
    a=read(R/'acceptance.json')
    assert not a['issues'] and all(a[k]=='DONE' for k in ['preflight','protocol','automated_P0','P1','P2','lawbench_status'])
    assert a['core_groups']==21 and a['core_predictions']==10206 and a['lawbench_predictions']==3600
    base=read(W/'ledger.json');addon=read(W/'logs/extension_ledger.json')
    assert base['remaining_gpu_h_forecast']==0 and all(t['done']==t['required'] and t['remaining_gpu_h_estimate']==0 for t in addon['totals'].values())
    runs=[r for r in base['stages'] if r['mode']=='formal']+addon['stages']
    assert all(r['status']=='DONE' for r in runs)
    n=collections.Counter()
    for r in runs:
        k=r['task'].split('-')[0]
        if k in ('test','dev','law','ppl','json'):
            f=W/'formal'/r['scale']/str(r.get('seed',7))/r['task']/'predictions.jsonl'
            assert sum(1 for _ in f.open('rb'))==r['n']
            n[k]+=r['n']
    assert n['test']==sum(a['test_predictions'].values())==14580 and n['dev']==1152 and n['law']==3600 and n['ppl']==3024
    assert n['json']==sum(a['json_predictions'].values())==1856
    stages=records('stages');costs=records('cost_by_phase')
    assert len(stages)==a['integrity']['whole_step_endpoints']==28
    t={k:sum(int(r[k]) for r in stages) for k in ['inputs','cpt_targets','sft_labels','samples','generated']}
    t.update({k:sum(float(r[k]) for r in stages) for k in ['effective_s','wall_s','discarded_s']})
    t.update(max_allocated_mib=max(float(r['peak_mib']) for r in stages))
    assert math.isclose(t['effective_s'],sum(r['effective_s'] for r in runs))
    gpu={k:sum(float(r['wall_s']) for r in costs if r['priority']==k)/3600 for k in ['smoke','P0','P1','P2']}
    assert math.isclose(sum(gpu.values())*3600,base['gpu_wall_finished_s'])
    assert sum(int(r['jobs']) for r in costs)==a['integrity']['gpu_jobs_checked']
    review=read(W/'review/latest.json')
    assert review['status']=='PENDING' and a['human']=='NOT_CONDUCTED'
    from fact_review import audit
    dual=audit(write=False)
    assert dual==a['model_review'] and dual['status']=='DONE'
    assert review['total']==1080 and review['unique']==520 and dual['normalized_pairs']==239
    assert dual['label_sha256']=='ec449a7f4e2ae73683bdad502f0f497ffd8610724784bab8f8a02ff12e7dd152'
    from credits import author
    owner=author()
    assert dual['primary']['fabricated']==102 and dual['all']['fabricated']==126
    assert dual['primary']['both']==92 and dual['primary']['either']==104
    assert dual['all']['both']==116 and dual['all']['either']==136
    from sensitivity import verify,spot_check
    verify()
    spot=spot_check()
    assert spot==a['ai_spotcheck'] and spot['human_reviewers']==0
    assert (spot['fabricated'],spot['agreement_original'],spot['agreement_deepseek'])==(2,30,29)
    fs={(r['scale'],r['method']):r for r in records('format_scores') if r['seed']=='7'}
    assert [int(fs['4B','A'][k]) for k in ('stard_strict','no_space','stard_normalized')]==[45,52,65]
    assert [int(fs['4B','C'][k]) for k in ('stard_strict','stard_normalized','cmmlu_strict','cmmlu_normalized')]==[63,63,206,214]
    fp={(r['metric'],r['mode'],r['contrast']):r for r in records('format_paired') if r['scale']=='4B' and r['seed']=='7'}
    for key,values in [(('stard','strict','interaction'),(-14,-22,-6)),
                       (('stard','normalized','interaction'),(-.67,-7.33,6)),
                       (('stard','normalized','C-A'),(-1.33,-7.33,4.67)),
                       (('cmmlu','normalized','C-A'),(-3,-6,0))]:
        assert tuple(round(float(fp[key][k]),2) for k in ('pp','lo95','hi95'))==values
    samples=[]
    for side in 'AB':
        with (W/'review'/review['folder']/('blank_'+side+'.csv')).open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        assert len(rr)==len({r['code'] for r in rr})==review['unique']
        assert all(not r[k] for r in rr for k in ['insufficient','fabricated','irrelevant','deadline_only','notes'])
        samples.append([(r['question'],r['answer']) for r in rr])
    assert samples[0]!=samples[1] and set(samples[0])==set(samples[1])
    pages={};layout=read(R/'layout_checks.json')
    for name in ['report_zh','paper_en','poster']:
        meta=subprocess.check_output(['pdfinfo',str(R/(name+'.pdf'))],text=True,env=dict(os.environ,LC_ALL='C'))
        pages[name]=int(re.search(r'Pages:\s+(\d+)',meta)[1])
        extracted=subprocess.check_output(['pdftotext',str(R/(name+'.pdf')),'-'],text=True)
        assert owner['student_id'] in extracted and (owner['zh'] in extracted or owner['en'] in extracted)
        assert 'DeepSeek' in extracted and not re.search(r'pending confirmation|review is pending|待完成|由成员据实',extracted)
        if name in layout:
            assert len(layout[name])==pages[name] and all(gap>=10 and over<=1 for _,_,gap,over in layout[name])
            assert not re.search(r'<img[^>]+src="(?!data:)',(R/(name+'.html')).read_text())
    assert pages['poster']==1 and pages['paper_en']==7 and (R/'paper_en.md').read_text().split('\n---\n')[-1].strip().startswith('# References')
    with zipfile.ZipFile(R/'poster.pptx') as z:
        assert all(x.encode() in z.read('ppt/slides/slide1.xml') for x in [owner['student_id'],owner['zh'],owner['en'],'DeepSeek'])
        assert z.testzip() is None and z.read('ppt/slides/slide1.xml').count(b'<a:t>')>15
    for name in ['README.md','data_card.md','pitch_en.md','defense_zh.md','review/README.md','report_zh.md','paper_en.md']:
        f=R/name;assert f.stat().st_size>100
        for href in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if href.startswith(('https://','http://','#')) or href=='final_checks.json':continue
            assert (f.parent/href).exists(),(name,href)
    pkg=read(R/'package_check.json')
    assert all(pkg[k]=='PASS' for k in ['hashes','aggregate_png_rebuild','paired_reconstruction','format_sensitivity'])
    assert pkg['sha256']==digest(R/'reproduce.zip') and not pkg['private_predictions_included']
    with zipfile.ZipFile(R/'reproduce.zip') as z:
        assert z.testzip() is None and len(z.namelist())==pkg['files']
        checks=z.read('SHA256SUMS').decode().splitlines()
        assert len(checks)==pkg['files']-1
        for line in checks:
            h,name=line.split('  ',1)
            assert h==hashlib.sha256(z.read(name)).hexdigest()
            assert not any(t.encode() in z.read(name) for t in (owner['student_id'],owner['zh'],owner['en']))
            if name in ['README.md','rebuild_figures.py']:continue
            ref=(W if name.startswith(('src/','configs/')) or name=='run' else R)/name
            assert digest(ref)==h,name
    out=dict(utc=now(),automation='DONE',human=a['human'],model_review=dual['status'],review_coverage=dual['all']['n'],blind_forms='PASS',pages=pages,counts=dict(n),generations=sum(n.values())-n['ppl'],formal_training=t,gpu_hours=gpu,all_gpu_hours=sum(gpu.values()),archive_sha256=pkg['sha256'],links='PASS',skipped=['DPO','long cases','summarization','joint retrieval'])
    out.update(ai_spotcheck=spot,format_checks=dict(panels=len(records('format_scores')),paired=len(records('format_paired')),status='PASS'))
    out['deliverables']={str(p.relative_to(R)):digest(p) for p in sorted(R.rglob('*')) if p.is_file() and p.name!='final_checks.json'}
    save(R/'final_checks.json',out);print({k:v for k,v in out.items() if k!='deliverables'})
if __name__=='__main__':check()
