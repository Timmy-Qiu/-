"""Rebuild selected aggregate tables and plots from frozen inputs in a clean directory."""
import json,os,shutil,subprocess,tempfile
from pathlib import Path
from pack import W,digest
def main():
    with tempfile.TemporaryDirectory(dir=W/'tmp') as tmp:
        clean=Path(tmp);(clean/'manifests').mkdir();(clean/'results').mkdir();(clean/'figures').mkdir();(clean/'reports').mkdir();(clean/'checkpoints').mkdir()
        (clean/'splits').symlink_to(W/'splits',target_is_directory=True);(clean/'src').symlink_to(W/'src',target_is_directory=True)
        (clean/'results/dev').symlink_to(W/'results/dev',target_is_directory=True)
        for key in ['word_import.json','bm25_word.json','freeze.json']:
            shutil.copy2(W/'manifests'/key,clean/'manifests'/key)
        for key in ['word_paired_dev.csv','bm25_cases_paired_dev.csv']:
            shutil.copy2(W/'results'/key,clean/'results'/key)
        env=dict(os.environ,W=str(clean))
        for script in ['dev_report.py','figures.py']:
            subprocess.run([os.environ['PY'],W/'src'/script],env=env,check=True)
        files=['results/dev_pilot_paired.csv','results/dev_pilot_summary.json','results/03_dev_conditions.csv','results/04_word_recall.csv','results/05_dev_paired.csv','results/08_dev_latency.csv']
        compared={p:digest(clean/p)==digest(W/p) for p in files};assert all(compared.values())
        assert all((clean/'figures'/n).stat().st_size>1000 for n in ['03_dev_conditions.png','04_word_recall.svg','05_dev_paired.pdf','08_dev_latency.png'])
        out=dict(stage='开发集聚合与绘图重建',same_table_hashes=compared,config_hash=digest(W/'manifests/freeze.json'),regenerated_plots=4)
        (W/'reports/cleanroom_aggregation.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
