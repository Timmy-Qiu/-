"""Local allowlist export. No model tensors, test questions, logs, review labels or predictions."""
from tables import *
import zipfile,tempfile,subprocess
def main():
    sources=sorted((W/'src').glob('*.py'))+[W/'run',W/'configs/protocol.json',W/'configs/legal_aliases.json',W/'configs/changes.md',W/'configs/extensions.md']
    if (W/'configs/lawbench.json').exists():sources.append(W/'configs/lawbench.json')
    info=read(R/'acceptance.json')
    save(R/'manifests/code.json',{str(p.relative_to(W)):digest(p) for p in sources})
    public={str(p.relative_to(W)):p.read_bytes() for p in sources}
    for p in [R/'environment.json',R/'requirements.txt',R/'data_card.md',R/'review/template.csv',R/'review/ai_spotcheck.json',R/'review/results.json',R/'review/README.md',R/'acceptance.json',*sorted((R/'manifests').glob('*.json'))]:
        public[str(p.relative_to(R))]=p.read_bytes()
    whitelist={'format_scores','format_dev','format_paired','fact_review','judge_agreement','lawbench','lawbench_paired','outcome_counts','json_diagnostics','extension_ppl','extension_paired','retrieval','control_screen','inference','cost_by_phase','training_seeds','resample_counts','main','sft_pool','sft_exposure','stages','chains','paired','scale_differences','historical_json','dev_selection','errors','ppl','sources','weights','by_seed','extension_results','json_dev','json_orig','json_extra'}
    for p in T.glob('*.csv'):
        if p.stem not in whitelist:continue
        public['tables/'+p.name]=p.read_bytes()
    public['README.md']=f'''# One GPU Hour for Chinese Law · B11

At equal GPU time, do ten minutes of CPT or GRPO improve on ten more minutes of SFT? All six adjusted primary intervals include zero. Adding statute retrieval to the base changed hits by +31, +3 and −25 out of 150 at 0.8B, 4B and 27B respectively.

This local subset contains source code, aggregate statistics and version checks. Its snapshot has {info["core_groups"]} of 21 core groups. Blank tables mean pending. The historical JSON diagnosis and X5/X74 parent stages use older checkpoints. No private data, per-item answers, model files, blind review mappings, author details or host job logs are supplied. Do not publish private inputs.

## Rebuild aggregate figures without private data

Use an environment with matplotlib and NumPy as pinned in requirements.txt. From the extracted root run `python3 rebuild_figures.py`. This recomputes tables/recomputed_main.csv using positive and negative counts. The script also reconstructs paired changes and intervals with NumPy from counts of within-stratum differences and histograms of the 10,000 bootstrap sums. It does not repeat the original private generation or resampling. The plots depend on the included aggregate tables. Use `sha256sum -c SHA256SUMS` before modifying the tree.

## Post hoc scoring check

See tables/format_scores.csv, format_dev.csv and format_paired.csv. Strict scores determine selection and the six primary comparisons. A separate diagnostic removes whitespace and trailing periods for STARD and accepts exactly one distinct A-D letter in CMMLU. On the same 4B answers A and C score 45 and 63 strict hits versus 65 and 63 after normalization. The retrieval interaction changes from -14.00 to -0.67 points. The rebuild verifies counts and pointwise intervals from aggregate histograms. The private source script is src/sensitivity.py.

## Case-fact audit
The two model judges were OpenAI Codex (GPT-6) and DeepSeek Flash. Codex also rechecked 30 existing pairs. Only aggregate agreement is supplied in review/ai_spotcheck.json. No human ratings were collected. See review/README.md for the two output formats, disagreements and decision rules. The aggregate rebuild checks both sets of contingency counts and reconstructs the rates. Raw responses, API receipts and the private author.json are excluded. With the original private files, run `bash run fact_review` to score saved judgments offline. Never run the optional paid second_judge command as part of an offline rebuild. Repeating model calls can change the judgments.

## Rebuild the private study with authorized inputs

1. Use a clean workspace. Extract this code as legal_b11_budget_v3 under it. For a new experiment only, archive the supplied configs/lawbench.json separately as the original registration before preflight. Its primary lock includes this run’s timestamps and identities. Keep the original experiment intact. Create report/test3_b11_budget/README.md in the workspace with the new experiment description and record the new protocol hashes. Set up test1/.venv with the pinned training stack and compatible CUDA. Install python-pptx and reportlab in an isolated deps directory. Install Playwright and its Chromium browser separately. The private poster renderer reads Poster_LLM.pptx from the workspace root. Its fallback is the public [course poster template](https://docs.google.com/presentation/d/1pBJuB-wazGyGHTiDNQ6msihS2cyyZDYL71VgE6o3FrE/edit) exported as tmp/templates/poster.pptx.
2. Obtain the Qwen snapshots at the revisions in tables/weights.csv under test1/models (27B), test2/models (0.8B) and test3/models (4B). Preserve repository metadata in configs/model.json under each test directory. The weight checks use SHA-256 and Git blob hashes. Do not replace a post-trained checkpoint with its base counterpart.
3. Obtain the data subject to the terms in tables/sources.csv. Use only permitted copies. For a bitwise check, obtain the authorized V2 snapshots of the manifests, frozen splits, indexes, query caches, processed arrays and signed historical run inventory. Keep them in the sibling legal_b11_v2 and report/test2/data directories. These are private dependencies. This package alone cannot regenerate the historical exposure exclusions, private case snapshot, Word archive, earlier adapters or exact model completions.
4. For an independent reconstruction, group cases before splitting. Deduplicate legal texts by title family and similarity. Keep protected historical queries separate. Reconstruct the 150 STARD, 300 CMMLU and 36 negative-control items and 64 development items using the data card. Preserve prompt-only inputs separately from labels. Use the original V2 laws, cail, benchmarks, unify, prepare, pack, encode_sft and retrieval_eval procedures in an isolated reconstruction directory. Rebuild BGE-M3 CLS, L2-normalized statute retrieval with 450-token chunks, 50-token overlap and top three cached passages. A different authorized subset requires a new registered protocol and new hashes. Never suppress an audit failure.
5. Where the authorized V2 inputs exist, execute `bash run schedule preflight`, then `bash run confirm` once to freeze the additional held-out subset before the first full summary. Run `bash run schedule smoke`, then `bash run schedule resume`. For a single stage use `bash run schedule train 4B C 7` after M, or `bash run schedule eval 4B test-A 7` after selection. Resume reads the latest committed state. On a shared server use the agreed device locks. The current script expects RTX 6000D, the shared V2 UUID lock directory and stage-specific limits.
6. Use `bash run summarize` in the private tree for complete rescoring, bootstrap intervals, charts, drafts and checks. The public rebuild reproduces the aggregate results and plots. Exact wall-clock endpoints vary with device load. Only compare within-configuration estimates backed by verified logs.

After P0 passes, read configs/extensions.md and run `bash run constraint_test`, `bash run extensions P1`, `bash run extensions P2`. For the transfer panel run `bash run lawbench register` before generation, then `bash run lawbench queue`. Finish with `bash run summarize` and `bash run package`. Use `bash run status` and `bash run monitor` to refresh the two ledgers. Never replace an existing lock or confirmation set in a resumed study. The authors and human reviewers must document their own contributions and labels. This bundle is not a submission.
'''.encode()
    public['rebuild_figures.py']=b"""from pathlib import Path
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
import tables
tables.R=base
tables.T=base/'tables'
import aggregate
aggregate.rebuild(tables.T)
import recount
recount.verify(tables.T)
import sensitivity
sensitivity.verify()
import plots
plots.main()
"""
    from credits import author
    owner=author()
    for name,value in public.items():
        assert not any(t.encode() in value for t in [owner['student_id'],owner['zh'],owner['en']]),name
        assert name.endswith(('.py','.md','.json','.txt','.csv')) or name=='run'
        assert not re.search(rb'(?:hf_[a-zA-Z0-9]{24,}|sk-[a-zA-Z0-9]{24,}|BEGIN .*PRIVATE[ ]KEY|[/]home/|[/]projects/|GPU-[0-9a-f]{8}-)',value),name
    public['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(public.items())).encode()
    archive=R/'reproduce.zip';tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(public.items()):z.writestr(k,v)
    with tempfile.TemporaryDirectory(dir=W/'tmp') as t:
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None;z.extractall(t)
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=t,check=True)
        subprocess.run([sys.executable,'rebuild_figures.py'],cwd=t,check=True)
        assert digest(Path(t)/'tables/recomputed_main.csv')==digest(T/'recomputed_main.csv')
        for f in (R/'figures').glob('*.png'):
            assert digest(Path(t)/'figures'/f.name)==digest(f)
        assert (Path(t)/'review/ai_spotcheck.json').read_bytes()==(R/'review/ai_spotcheck.json').read_bytes()
    tmp.replace(archive)
    save(R/'package_check.json',dict(sha256=digest(archive),files=len(public),hashes='PASS',aggregate_png_rebuild='PASS',paired_reconstruction='PASS',format_sensitivity='PASS',privacy_screen='allowlist + scan',private_predictions_included=False))
if __name__=='__main__':main()
