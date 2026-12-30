"""Strict checkpoint evaluation with explicit per-modality inference seeds."""
import argparse
import json
import os
from pathlib import Path
import torch
from hpra import HPRA
from data import SingleModDataset, evaluate, set_seed
from incremental_adapter import MODALITY_ORDER
from train import loader

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--dataset-root',required=True)
    p.add_argument('--base-checkpoint',required=True)
    p.add_argument('--index',default=str(Path(__file__).resolve().parent/'protocol/mmfi.json'))
    p.add_argument('--inference-seed',type=int,default=3407)
    a=p.parse_args()
    checkpoint=Path(a.checkpoint).resolve()
    base=Path(a.base_checkpoint).resolve()
    root=Path(a.dataset_root).resolve()
    index=json.loads(Path(a.index).read_text())
    c=json.loads((checkpoint.parent/'run_config.json').read_text())
    os.chdir(Path(__file__).resolve().parent)
    set_seed(c['seed'])
    model=HPRA(str(base))
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if 'model' in state:state=state['model']
    seen=[m for m in c['modalities'] if any(k.startswith('heads.'+m+'.') or k.startswith('base_adapters.'+m+'.') or k.startswith('interface_adapters.'+m+'.') for k in state)]
    if not seen:raise RuntimeError('No routes detected; use a trained interface checkpoint')
    for m in seen:model.add_modality(m)
    model.load_state_dict(state,strict=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    results={}
    for m in seen:
        seed=a.inference_seed+100*MODALITY_ORDER.index(m)
        set_seed(seed)
        ds=SingleModDataset(index['modalities'][m]['test'],str(root),m)
        vals=evaluate(model,loader(ds,m,16,False,seed),m,[x==m for x in MODALITY_ORDER],device)
        results[m]=dict(zip(['coordinate_sum_mse','mpjpe','pampjpe'],map(float,vals)))
    print(json.dumps(dict(inference_seed=a.inference_seed,results=results),indent=2))
if __name__=='__main__':main()
