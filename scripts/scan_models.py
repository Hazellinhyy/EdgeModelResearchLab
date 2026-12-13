#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default=str(ROOT/'models')); ap.add_argument('--json',default=str(ROOT/'results/model_inventory.json')); a=ap.parse_args()
    root=Path(a.root); found=[]
    for p in sorted(root.rglob('*')):
        if p.is_file() and (p.suffix.lower()=='.gguf' or (p.is_dir() and (p/'config.json').exists())):
            pass
    for p in sorted(root.rglob('*.gguf')):
        size=p.stat().st_size
        found.append({'id':p.stem,'path':str(p.resolve()),'format':'GGUF','size_bytes':size,'size_mb_decimal':round(size/1_000_000,2),'sha256':sha256(p)})
    # HF/MLX model folders: detect config.json without descending into their files as separate models.
    for cfg in sorted(root.rglob('config.json')):
        d=cfg.parent
        if any(Path(x['path']).parent==d for x in found): continue
        total=sum(x.stat().st_size for x in d.rglob('*') if x.is_file())
        found.append({'id':d.name,'path':str(d.resolve()),'format':'HF/MLX directory','size_bytes':total,'size_mb_decimal':round(total/1_000_000,2),'sha256':None})
    out=Path(a.json); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(found,ensure_ascii=False,indent=2))
    print(json.dumps(found,ensure_ascii=False,indent=2)); print(f'\nFound {len(found)} model(s). Inventory: {out}')
if __name__=='__main__': main()
