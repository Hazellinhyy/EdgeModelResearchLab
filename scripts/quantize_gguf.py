#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
from pathlib import Path

p=argparse.ArgumentParser(description='Convert HF model to GGUF and quantize with llama.cpp.')
p.add_argument('--hf-model',required=True); p.add_argument('--out-dir',required=True); p.add_argument('--quant',default='Q4_K_M'); p.add_argument('--imatrix-data',default=None); p.add_argument('--llama-cpp-dir',default=os.environ.get('LLAMA_CPP_DIR',''))
a=p.parse_args(); d=Path(a.llama_cpp_dir)
if not d.exists(): raise SystemExit('Set --llama-cpp-dir or LLAMA_CPP_DIR to your llama.cpp checkout.')
converter=d/'convert_hf_to_gguf.py'; quant=shutil.which('llama-quantize') or str(d/'build/bin/llama-quantize')
if not converter.exists() or not Path(quant).exists(): raise SystemExit('Missing converter or llama-quantize. Build/install llama.cpp first.')
out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
fp16=out/'model-f16.gguf'; target=out/f'model-{a.quant}.gguf'
subprocess.run(['python',str(converter),a.hf_model,'--outfile',str(fp16),'--outtype','f16'],check=True)
cmd=[quant,str(fp16),str(target),a.quant]
if a.imatrix_data: cmd += ['--imatrix',a.imatrix_data]
subprocess.run(cmd,check=True)
print(f'Created {target} ({target.stat().st_size:,} bytes)')
print('NOTE: imatrix quantization is calibration-aware PTQ, not QAT.')
