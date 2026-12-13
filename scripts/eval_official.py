#!/usr/bin/env python3
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description='Run official lm-evaluation-harness tasks against HF/MPS or llama.cpp OpenAI-compatible completion API.')
    p.add_argument('--backend',choices=['local-completions','hf'],required=True)
    p.add_argument('--tasks',required=True,help='Comma-separated upstream task/group names, e.g. ceval-valid,cmmlu,ifeval')
    p.add_argument('--model-name',default='local-model'); p.add_argument('--base-url',default='http://127.0.0.1:8080/v1/completions')
    p.add_argument('--tokenizer',default=None,help='HF tokenizer ID/path. Recommended for loglikelihood tasks on GGUF.')
    p.add_argument('--model-path',default=None); p.add_argument('--fewshot',type=int,default=0); p.add_argument('--device',default='mps')
    p.add_argument('--limit',type=int,default=None,help='Smoke-test only; do not use limited results for official comparison.')
    p.add_argument('--batch-size',default='1'); p.add_argument('--max-gen-toks',type=int,default=512); p.add_argument('--chat-template',action='store_true')
    p.add_argument('--output-dir',default='results/official'); p.add_argument('--artifact-path',default=None,help='Local GGUF file or HF model directory; hash/size recorded in metadata'); p.add_argument('--extra-args',nargs='*',default=[])
    a=p.parse_args(); tasks=[x.strip() for x in a.tasks.split(',') if x.strip()]
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S'); out=ROOT/a.output_dir/stamp; out.mkdir(parents=True,exist_ok=True)
    if a.backend=='local-completions':
        if not a.base_url.endswith('/v1/completions'): print('WARNING: loglikelihood tasks require a completion endpoint, not chat-completions.',file=sys.stderr)
        args=f'model={a.model_name},base_url={a.base_url},num_concurrent=1,max_gen_toks={a.max_gen_toks}'
        if a.tokenizer: args+=f',tokenizer={a.tokenizer}'
        cmd=['lm-eval','run','--model','local-completions','--model_args',args,'--tasks',*tasks,'--num_fewshot',str(a.fewshot),'--batch_size',a.batch_size,'--output_path',str(out),'--log_samples']
    else:
        if not a.model_path: raise SystemExit('--model-path required for hf backend')
        args=f'pretrained={a.model_path},dtype=auto,trust_remote_code=True'
        cmd=['lm-eval','run','--model','hf','--model_args',args,'--tasks',*tasks,'--device',a.device,'--num_fewshot',str(a.fewshot),'--batch_size',a.batch_size,'--output_path',str(out),'--log_samples']
    if a.chat_template: cmd.append('--apply_chat_template')
    if a.limit is not None: cmd += ['--limit',str(a.limit)]
    cmd += a.extra_args
    artifact_meta=None
    if a.artifact_path:
        apath=Path(a.artifact_path)
        if apath.is_file():
            h=hashlib.sha256()
            with apath.open('rb') as f:
                for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
            artifact_meta={'path':str(apath.resolve()),'size_bytes':apath.stat().st_size,'sha256':h.hexdigest()}
        elif apath.is_dir():
            files=sorted(x for x in apath.rglob('*') if x.is_file())
            h=hashlib.sha256(); total=0
            for fp in files:
                rel=str(fp.relative_to(apath)); h.update(rel.encode()); h.update(bytes.fromhex(hashlib.sha256(fp.read_bytes()).hexdigest())); total+=fp.stat().st_size
            artifact_meta={'path':str(apath.resolve()),'size_bytes':total,'sha256_tree':h.hexdigest(),'file_count':len(files)}
    meta={'created_at':datetime.datetime.now().isoformat(),'backend':a.backend,'tasks':tasks,'fewshot':a.fewshot,'limit':a.limit,'artifact':artifact_meta,'command':cmd,'warning':'Limited runs are smoke tests only; compare full benchmark runs with identical protocol.'}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    print('Output:',out); print('Command:', ' '.join(cmd),flush=True)
    rc=subprocess.run(cmd,cwd=ROOT,check=False).returncode
    if rc: raise SystemExit(rc)
    print('Evaluation finished. Preserve this directory and its raw samples.')
if __name__=='__main__': main()
