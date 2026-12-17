import importlib.util,json
from pathlib import Path
from transformers import AutoTokenizer
root=Path('/projects/qty/cpt_fulltext_v1')
spec=importlib.util.spec_from_file_location('cpt_pipeline',root/'scripts/prepare_cpt.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
tok=AutoTokenizer.from_pretrained('/projects/qty/test1/models/Qwen3.5-27B',local_files_only=True)
body=('第一条 为保护合法权益，依据有关法律制定本办法。\n第二条 数值123.45、中文括号（测试）、Unicode字符😀应当完整保留。\n'*300)+'最后一条：全文结束。'
parts=list(m.chunks(body,'分块完整性核验',tok))
assert ''.join(body[a:b] for a,b,text,ids in parts)==body
assert all(len(ids)+1<=1024 for a,b,text,ids in parts)
assert all(text=='分块完整性核验\n'+body[a:b] for a,b,text,ids in parts)
assert parts[-1][1]==len(body)
matcher=m.Matcher(['abcdef','bcdefg','中国合同法'])
assert matcher.contains('xxabcdefyy') and matcher.contains('xxbcdefgyy') and matcher.contains('中国合同法正文')
assert not matcher.contains('abcde') and not matcher.contains('中华人民共和国')
assert m.family('《测试法规》（2020年修正）')==m.family('测试法规')
assert m.signature(parts[0][3])==m.signature(parts[0][3])
report=dict(full_text_reconstructed=True,unicode_boundaries_preserved=True,chunk_limit_passed=True,matcher_overlap_and_negative_passed=True,title_version_grouping_passed=True,synthetic_chunks=len(parts))
(root/'audit/pipeline_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
