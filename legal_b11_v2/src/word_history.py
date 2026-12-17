"""Link local Word files to verified historical NPC copies and resolve provenance metadata."""
import collections,json,re
from pathlib import Path
from word_import import read_doc,catalog,checksum
from laws import W,family,norm,sha
from unify import records
from pack import digest
def main():
    snapshot=next((W.parent/'test1/data/official_laws').glob('*/manifest.jsonl'));roots=snapshot.parent
    incoming=list(records(W/'raw/word/cpt_word.jsonl'));keys={sha(norm(r['text'].split('\n',1)[-1])):r for r in incoming}
    cat=catalog();old=collections.defaultdict(list)
    for r in records(W/'processed/laws_index.jsonl'):old[family(r['title'])].append((r['version'][:10],sha(norm(r['text'].split('\n',1)[-1]))))
    linked=[];added=[];counts=collections.Counter();conflicts=[];lookup=[];seen=set()
    for r in records(snapshot):
        if r['source']!='npc':continue
        rel=r.get('file')
        if not rel:counts['missing_historical_body']+=1;continue
        path=roots/rel
        if path.suffix!='.docx':continue
        raw=path.read_bytes();body=read_doc(raw);key=sha(norm(body));fam=family(r['title']);date=r['published'];assert len(norm(body))>=30
        if key in seen:counts['duplicate_inside_archive']+=1;continue
        seen.add(key)
        common=dict(title=r['title'],source_id=r['id'],published=date,effective=r['effective'],authority=r['authority'],source_status=r['source_status'],archive_member=rel,bytes_sha256=checksum(raw),text_hash=key)
        if key in keys:
            current=keys[key]
            if current['version']!=date:
                conflicts.append(dict(id=current['id'],file_date=current['version'],historic_date=date));continue
            linked.append(dict(**common,member_id=current['id']));counts['matched_incoming_body_and_date']+=1
        elif any(h==key for d,h in old[fam]):counts['matches_parquet_body']+=1
        elif any(d==date for d,h in old[fam]):counts['same_date_different_text']+=1;conflicts.append(dict(source_id=r['id'],title=r['title'],file_date=date,reason='同标题同日期但规范化文本不同'))
        else:
            counts['additional_verified_archive_body']+=1
            added.append(dict(id='archive-'+key,source='npc_word_historical',source_id=r['id'],group_id='lf-'+sha(fam),title=r['title'],text=r['title']+'\n'+body,version=date,sha256=key,split='supplement',task='public_statute',parent_ids=[],office=r['authority'],status=r['source_status'],effective_date=r['effective']))
        for label,col in [('公布日期','published'),('施行日期','effective'),('发布机关','authority')]:
            if r.get(col):lookup.append(dict(id='archive-'+r['id']+'-'+col,prompt=f'根据资料快照，《{r["title"]}》的{label}是什么？',answer=r[col],source_id=r['id'],source='npc_word_historical',historical_exposure='已在历史资料库出现'))
    for path,pool in [(W/'manifests/word_history_links.jsonl',linked),(W/'processed/word_historical_supplement.jsonl',added),(W/'manifests/word_date_conflicts.jsonl',conflicts),(W/'raw/word/lookup_historical_word.jsonl',lookup)]:
        with path.open('w') as f:
            for row in pool:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (W/'manifests/word_history.json').write_text(json.dumps(dict(counts=counts,verified_docx=len(seen),lookup_rows=len(lookup),incoming_date_conflicts=len(conflicts),manifest_sha256=digest(snapshot)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
