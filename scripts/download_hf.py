#!/usr/bin/env python3
import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

p=argparse.ArgumentParser(description='Download any Hugging Face model/file; no model IDs are hard-coded.')
p.add_argument('--repo-id', required=True)
p.add_argument('--filename', help='Exact file path in repository. If omitted, downloads snapshot (all files).')
p.add_argument('--output-dir', default='models/downloaded')
p.add_argument('--revision', help='Optional pin to the exact repository commit.')
p.add_argument('--list', action='store_true', help='List repository files and sizes, then exit.')
p.add_argument('--allow-patterns', nargs='*', help='Optional snapshot allow patterns, e.g. *.gguf *.json')
a=p.parse_args()
api=HfApi()
if a.list:
    revision = api.model_info(a.repo_id, revision=a.revision, files_metadata=True)
    print(f"Revision: {revision.sha}")
    for entry in revision.siblings or []:
        size = entry.size if entry.size is not None else "?"
        print(f"{size:>12}  {entry.rfilename}")
    raise SystemExit(0)
out=Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
if a.filename:
    path=hf_hub_download(repo_id=a.repo_id, filename=a.filename, local_dir=str(out), revision=a.revision)
    print(path)
else:
    path=snapshot_download(repo_id=a.repo_id, local_dir=str(out), allow_patterns=a.allow_patterns, revision=a.revision)
    print(path)
