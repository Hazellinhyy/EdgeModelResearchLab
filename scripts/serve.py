#!/usr/bin/env python3
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser(description='Start llama-server for a discovered local GGUF.')
ap.add_argument('--model-id',required=True); ap.add_argument('--port',type=int,default=8080); ap.add_argument('--ctx',type=int,default=4096); ap.add_argument('--ngl',type=int,default=99)
a=ap.parse_args()
inv=ROOT/'results/model_inventory.json'
if not inv.exists(): subprocess.run(['python',str(ROOT/'scripts/scan_models.py')],check=True)
import json

items=json.loads(inv.read_text()); matches=[x for x in items if x['id']==a.model_id or Path(x['path']).name==a.model_id]
if not matches: raise SystemExit(f'Model not found: {a.model_id}. Run python scripts/scan_models.py')
model=matches[0]
if model['format']!='GGUF': raise SystemExit('This launcher currently starts GGUF only. Use HF backend for HF/MLX directories.')
exe=shutil.which('llama-server')
if not exe:
    import os
    d=os.environ.get('LLAMA_CPP_DIR'); candidate=Path(d)/'build/bin/llama-server' if d else None
    if candidate and candidate.exists(): exe=str(candidate)
if not exe: raise SystemExit('llama-server not found. Add it to PATH or set LLAMA_CPP_DIR.')
cmd=[exe,'-m',model['path'],'--host','127.0.0.1','--port',str(a.port),'-c',str(a.ctx),'-ngl',str(a.ngl),'--alias',model['id']]
print('Starting:', ' '.join(cmd),flush=True)
subprocess.run(cmd,check=False)
