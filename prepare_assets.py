"""Import trusted local assets with exact checksum verification."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    for name,expected in json.loads((ROOT/'ASSETS.json').read_text()).items():
        dst=ROOT/name
        if a.check:
            if not dst.is_file() or digest(dst)!=expected:raise RuntimeError(f'Missing or mismatched asset: {name}')
        else:
            if a.source is None:p.error('--source is required unless --check is used')
            src=a.source/name
            if not src.exists() and name.startswith('encoder/'):
                legacy_name=name.replace('encoder/', 'backbones/', 1).replace('_encoder/', '_benchmark/')
                src=a.source/legacy_name
            if not src.exists() and name.startswith('weights/base_seed'):
                seed=Path(name).stem.removeprefix('base_seed')
                src=a.source/f'experiments/2026-09-11-rria-module-ablation-clean-split/runs/base_seed{seed}/rgb_base.pth'
            if not src.is_file() or digest(src)!=expected:raise RuntimeError(f'Missing or mismatched source: {name}')
            if dst.exists() and digest(dst)!=expected:raise RuntimeError(f'Refusing to overwrite: {name}')
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():shutil.copyfile(src,dst)
        print('Verified:',name)
if __name__=='__main__':main()
