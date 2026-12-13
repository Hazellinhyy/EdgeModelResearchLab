#!/usr/bin/env python3
"""Generate candidate targets from a local OpenAI-compatible teacher endpoint. Review before training."""
import argparse
import json
from pathlib import Path

import requests

p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--base-url',default='http://127.0.0.1:8080/v1/chat/completions'); p.add_argument('--model',default='teacher'); p.add_argument('--system',default='请准确完成用户任务。只依据输入，不得编造事实；无法确定时明确说明。'); p.add_argument('--temperature',type=float,default=0.2); p.add_argument('--max-tokens',type=int,default=1024); a=p.parse_args()
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
with open(a.input,encoding='utf-8') as src, open(out,'w',encoding='utf-8') as dst:
    for i,line in enumerate(src,1):
        if not line.strip(): continue
        row=json.loads(line); prompt=row.get('prompt') or row.get('input')
        if not prompt: continue
        payload={'model':a.model,'messages':[{'role':'system','content':a.system},{'role':'user','content':prompt}],'temperature':a.temperature,'max_tokens':a.max_tokens}
        r=requests.post(a.base_url,json=payload,timeout=600); r.raise_for_status(); answer=r.json()['choices'][0]['message']['content']
        dst.write(json.dumps({'id':row.get('id',str(i)),'prompt':prompt,'completion':answer,'review_status':'UNREVIEWED'},ensure_ascii=False)+'\n')
        if i%10==0: print(f'Generated {i}',flush=True)
print(f'Candidates written to {out}. They are UNREVIEWED and must not be trained blindly.')
