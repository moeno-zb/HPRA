"""Two-stage real-data CPU smoke including HRM; not a benchmark run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',required=True);a=p.parse_args()
    index=json.loads((ROOT/'protocol/mmfi.json').read_text())
    for m in ['rgb','depth']:
        for s in ['train','val','test']:index['modalities'][m][s]=index['modalities'][m][s][:2]
    with tempfile.TemporaryDirectory(prefix='hpra-smoke-') as temp:
        d=Path(temp);(d/'index.json').write_text(json.dumps(index))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        cmd=[sys.executable,str(ROOT/'train.py'),'--index',str(d/'index.json'),
             '--dataset-root',str(Path(a.dataset_root).resolve()),'--base-checkpoint',str(ROOT/'weights/base_seed3407.pth'),
             '--output-dir',str(d/'run'),'--modalities','rgb','depth','--epochs','1','--batch-size','2']
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        result=json.loads((d/'run/final_test.json').read_text())
        assert len(result['per_modality'])==2
        stages=json.loads((d/'run/stage_selection.json').read_text())
        assert stages[-1]['private_replay'], 'HRM did not execute'
        subprocess.run([sys.executable,str(ROOT/'evaluate_checkpoint.py'),
            '--checkpoint',str(d/'run/stage_02_depth.pth'),
            '--base-checkpoint',str(ROOT/'weights/base_seed3407.pth'),
            '--index',str(d/'index.json'),'--dataset-root',str(Path(a.dataset_root).resolve())],
            cwd=ROOT,env=env,check=True)
        print('PASS: two-stage training, checkpoint selection, HRM and final evaluation')
if __name__=='__main__':main()
