"""Run the HaluFake candidate filters in a scratch directory and verify the exact order."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

from reproduce import ROOT, SRC, read_rows, require

def main():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / 'fake'
        shutil.copytree(ROOT / 'pipeline/fake', root, ignore=shutil.ignore_patterns('data','output','logs','__pycache__'))
        work = root / 'data/zh_refusal'
        (work / 'save').mkdir(parents=True)
        (work / 'ext_sources').mkdir()
        shutil.copyfile(SRC / 'fake_candidates.jsonl', work / 'save/_candidates.jsonl')
        shutil.copyfile(SRC / 'fake_existence.jsonl', work / 'ext_sources/existence_cache.jsonl')
        for args in [('build_unified_schema.py','finalize'), ('relabel_methods_m123.py',)]:
            subprocess.run([sys.executable, '-B', 'scripts_zh/'+args[0], *args[1:]], cwd=root, check=True)
        rows=read_rows(work / 'save/_row2cidx.jsonl')
        expected=read_rows(SRC / 'fake_quota.jsonl')
        require(rows==expected,'The selected candidate indices or labels differ from the snapshot')
        print('Verified all',len(rows),'candidate IDs, labels and positions.')

if __name__=='__main__':
    main()
