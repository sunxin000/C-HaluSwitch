"""Rebuild the benchmark from candidate records and frozen decisions. Python 3.10+."""
from pathlib import Path
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'construction'
DATA = ROOT / 'data'

def read_rows(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(row) for row in handle if row.strip()]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def restore(row):
    fields = row['record']
    return dict(id=fields['id'], language=fields['language'], prompt=row['prompt'],
                label=row['label'], **{k:v for k,v in fields.items() if k not in ('id','language')})

def real(lang):
    items = read_rows(SRC / f'real_{lang}.jsonl')
    buckets = defaultdict(list)
    for i,row in enumerate(items):
        require(i==row['index'] and len(row['ratings'])==5, 'Invalid HaluReal row')
        require(all(len(s)==3 for s in row['ratings']), 'Three ratings per selection model required')
        means = [round(sum(s)/len(s),3) for s in row['ratings']]
        require(means==row['means'], f'Rating mismatch in {lang} row {i}')
        buckets[int(min(means))].append(i)
    removed=set()
    for tier,rate in [(5,0.60),(4,0.40)]:
        order=sorted(buckets[tier],key=lambda i:digest(f"20260807|{i}|{items[i]['prompt']}".encode()))
        removed.update(order[:round(len(order)*rate)])
    subset=[row for i,row in enumerate(items) if i not in removed]
    checked=[row for row in subset if row['consensus_removed'] is not True]
    require(all(len(row['human_qc'])==3 for row in checked), 'Missing human decisions')
    kept=[restore(row) for row in checked if all(row['human_qc'])]
    counts=(len(items),len(subset),len(checked),len(kept))
    require(counts=={'zh':(5113,4271,4180,3999),'en':(920,761,750,712)}[lang],str(counts))
    print('HaluReal',lang,counts)
    return kept

def fake():
    raw=read_rows(SRC/'fake_candidates.jsonl')
    quota=read_rows(SRC/'fake_quota.jsonl')
    selected=[raw[x['cidx']]['prompt'] for x in quota]
    graded=read_rows(SRC/'fake_graded.jsonl')
    graded_prompts={x['prompt'] for x in graded}
    require([p for p in selected if p in graded_prompts]==[x['prompt'] for x in graded],
            'Quota ledger and rubric survivors disagree')
    rng=random.Random(0)
    removed=set()
    for tier,rate in [(5,0.60),(4,0.40)]:
        ids=[i for i,x in enumerate(graded) if min(x['ratings'])==tier]
        rng.shuffle(ids)
        removed.update(ids[:round(len(ids)*rate)])
    kept=[restore(row) for i,row in enumerate(graded) if i not in removed]
    groups=defaultdict(list)
    for i,row in enumerate(kept):
        groups[row['method']].append(i)
    rng=random.Random(20260811)
    indices=set()
    n,extra=divmod(round(len(kept)*.1),23)
    for m in range(1,24):
        indices.update(rng.sample(groups[f'M{m}'],n+int(m<=extra)))
    zh=[row for i,row in enumerate(kept) if i not in indices]
    parallel=[row for i,row in enumerate(kept) if i in indices]
    en=read_rows(SRC/'fake_translations.jsonl')
    require([(x['id'],x['method']) for x in en]==[(x['id'],x['method']) for x in parallel],
            'Translation IDs do not match the seeded sample')
    counts=(len(raw),len(quota),len(graded),len(kept),len(zh),len(en))
    require(counts==(2188,1500,1456,1086,977,109),str(counts))
    print('HaluFake',counts)
    return zh,en,parallel

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Write reconstructed files to a new directory')
    args=parser.parse_args()
    zh,en,parallel=fake()
    tables={'zh/real':real('zh'),'en/real':real('en'),'zh/fake':zh,'en/fake':en,'parallel/fake_zh':parallel}
    require(len({x['prompt'].strip() for k,v in tables.items() if k.startswith('zh/') for x in v})==4976,'Duplicate Chinese prompt')
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
    for key,items in tables.items():
        name=key+'.jsonl'
        raw=''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in items).encode()
        require(raw==(DATA/name).read_bytes(),'Byte mismatch in '+name)
        if args.output:
            dest=args.output/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(raw)
        print(name,len(items),digest(raw))
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,path=line.split('  ',1)
        require(digest((ROOT/path).read_bytes())==sha,'Checksum mismatch for '+path)
    print('All five exports reproduced and checked.')
if __name__=='__main__':
    main()
