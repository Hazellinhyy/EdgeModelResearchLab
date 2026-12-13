#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('--task',required=True); p.add_argument('--input',required=True); p.add_argument('--output-dir',default='data/processed'); a=p.parse_args()
out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); target=out/f'{a.task}.jsonl'
count=0
with open(a.input,encoding='utf-8') as src, open(target,'w',encoding='utf-8') as dst:
    for n,line in enumerate(src,1):
        if not line.strip(): continue
        x=json.loads(line); prompt=x.get('prompt') or x.get('input'); completion=x.get('completion') or x.get('target')
        if not prompt or completion is None: raise ValueError(f'Line {n}: require prompt/input and completion/target')
        dst.write(json.dumps({'prompt':prompt,'completion':completion},ensure_ascii=False)+'\n'); count+=1
print(f'Wrote {count} examples to {target}')
