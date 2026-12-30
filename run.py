"""Portable entrypoint for full HPRA training with 5% HRM."""
import argparse
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-root',required=True)
    p.add_argument('--seed',type=int,choices=[3407,3408,3409],default=3407)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    output=Path(a.output_dir).resolve()
    if output.exists() and any(output.iterdir()):p.error('Output directory must be empty')
    cmd=[sys.executable,str(ROOT/'train.py'),'--dataset-root',str(Path(a.dataset_root).resolve()),
         '--index',str(ROOT/'protocol/mmfi.json'),'--base-checkpoint',str(ROOT/f'weights/base_seed{a.seed}.pth'),
         '--output-dir',str(output),'--seed',str(a.seed),'--epochs','10','--batch-size','16','--lr','0.0001',
         '--selection-split','val']
    if a.dry_run:print(' '.join(cmd));return
    subprocess.run([sys.executable,str(ROOT/'prepare_assets.py'),'--check'],check=True)
    subprocess.run(cmd,cwd=ROOT,check=True)
if __name__=='__main__':main()
