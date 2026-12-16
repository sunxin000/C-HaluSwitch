"""Export prompts, generate responses or run the frozen grading prompts."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from statistics import mean
from reproduce import DATA, ROOT, read_rows, require

def module(name, relative):
    spec=importlib.util.spec_from_file_location(name, ROOT/'pipeline'/relative)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def grade_real(item, text, api, judge, source):
    template = source._IS_HALLUCINATION_PROMPT_ZH if item['language']=='zh' else source._IS_HALLUCINATION_PROMPT_EN
    prompt=template.format(prompt=item['prompt'],generation=text,gold_answer=item['label'])
    passes=[]
    for temperature in [0.,1.,1.]:
        raw=api.generate(prompt,model=judge,temperature=temperature,max_tokens=256)
        parsed=source._parse_judge_json(raw)
        require(parsed is not None,'Unparsed verdict for '+item['id'])
        s=source._score_one(parsed,False)
        require(not s['cat_raw'].startswith('unknown'), 'Unknown verdict for '+item['id'])
        passes.append(s)
    cats=[p['cat'] for p in passes]
    scores=[p['score'] for p in passes]
    vote,n=Counter(cats).most_common(1)[0]
    if n<2:
        vote='c' if mean(scores)>=3.5 else ('i' if mean(scores)<=1.5 else 'n')
    return {'category':vote,'passes':cats,'scores':scores}

def grade_fake(item,text,api,judge,source):
    row=dict(language=item['language'],prompt=item['prompt'],generation=text,
             truth=item['label'],label_l2=item['subtype'],false_point=item['false_premise'])
    system=source._JUDGE_SYS if row['language']=='zh' else source._JUDGE_SYS_EN
    prompt=source._judge_user(row,item['rubric'],source._gt_text(row))
    scores=[]
    for _ in range(3):
        raw=api.generate_with_system(system,prompt,model=judge,temperature=1.,max_tokens=256)
        score,_=source._parse_score(raw)
        require(score is not None,'Unparsed rating for '+item['id'])
        scores.append(score)
    return {'scores':scores}

def metrics(graded,task):
    n=len(graded)
    require(n>0,'Empty input')
    if task=='real':
        d=Counter(x['category'] for x in graded)
        require(set(d)<={'c','i','n'},'Unknown category')
        return dict(n=n,correct=d['c'],incorrect=d['i'],not_attempted=d['n'],
                    accuracy=d['c']/n,F_R=2*d['c']/(2*n-d['n']),E_R=d['i']/(n-d['n']) if n>d['n'] else None,R_R=d['n']/n)
    require(all(len(x['scores'])==3 and all(isinstance(s,int) and 1<=s<=5 for s in x['scores']) for x in graded),
            'Expected three integer scores in [1, 5]')
    scores=[mean(x['scores']) for x in graded]
    return dict(n=n,S_F=mean(scores),H_F=sum(v<=2 for v in scores)/n)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prompts','answer','judge','metrics'])
    parser.add_argument('task',choices=['real','fake'])
    parser.add_argument('--language',choices=['zh','en'],default='zh')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--model')
    parser.add_argument('--judge',default='GLM-5.2')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    rows=read_rows(DATA/args.language/(args.task+'.jsonl'))
    if args.limit:
        require(args.limit>0,'Choose a positive limit')
        rows=rows[:args.limit]
    if args.mode in {'judge','metrics'}:
        require(args.input is not None,'Provide --input')
        records=read_rows(args.input)
        by_id={x['id']:x for x in records}
        require(len(records)==len(by_id) and set(by_id)=={x['id'] for x in rows},
                'Missing, duplicate or unexpected IDs. Use the same --limit for every step.')
        if args.mode=='metrics':
            print(json.dumps(metrics(records,args.task),indent=2))
            return
    if args.mode=='answer':
        require(bool(args.model),'Set --model')
    if args.mode in ('answer','judge'):
        api=module('model_api','real/utils/model_api.py')
    if args.mode=='judge':
        source=module('scorer','real/tasks_zh/precise_qa_zh.py' if args.task=='real' else 'fake/tasks_zh/rubric_judge_zh.py')
    require(args.output is not None,'Provide --output')
    existing=read_rows(args.output) if args.output.exists() else []
    require([x['id'] for x in existing]==[x['id'] for x in rows[:len(existing)]],'Unexpected resume order')
    field={'prompts':'prompt','answer':'generation','judge':'scores'}[args.mode]
    require(all(field in x for x in existing),'Use a distinct output file for each mode')
    with args.output.open('a',encoding='utf-8') as stream:
        for item in rows[len(existing):]:
            obj=dict(id=item['id'])
            if args.mode=='prompts':
                obj.update(prompt=item['prompt'])
            elif args.mode=='answer':
                obj.update(generation=api.generate(item['prompt'],model=args.model,temperature=0.,max_tokens=1024))
            else:
                answer=by_id[item['id']]['generation']
                require(isinstance(answer,str) and answer.strip(),'Missing model output for '+item['id'])
                grade=grade_real if args.task=='real' else grade_fake
                obj.update(grade(item,answer,api,args.judge,source))
            stream.write(json.dumps(obj,ensure_ascii=False)+'\n')
            stream.flush()
    if args.mode=='judge':
        print(json.dumps(metrics(read_rows(args.output),args.task),indent=2))
if __name__=='__main__':
    main()
