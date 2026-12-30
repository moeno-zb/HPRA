"""CPU smoke test: real model, initialization, backprop, and historical isolation."""
import os
from pathlib import Path
import torch
from hpra import HPRA
from data import make_inputs, set_seed
from incremental_adapter import MODALITY_ORDER

os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(2)
set_seed(3407)
model = HPRA('weights/base_seed3407.pth')
state = torch.load('weights/base_seed3407.pth', map_location='cpu')
if 'model' in state: state = state['model']
matched = set(state) & set(model.base.state_dict())
assert matched, 'Base checkpoint has no matching tensors'
print('Base checkpoint matched tensors:', len(matched))
model.set_train_stage('rgb')
x = torch.randn(2,17,2)
flags = [True,False,False,False,False]
args = make_inputs('rgb',x,torch.device('cpu'))
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
model.train()
y = model(*args,flags)
assert y.shape == (2,17,3) and torch.isfinite(y).all()
loss = (y-torch.randn_like(y)).square().mean()
loss.backward()
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
assert all(p.grad is None for p in model.base.parameters())
assert model.interface_adapters['rgb'].up.weight.grad.abs().sum() > 0
optimizer.step()
model.eval()
with torch.no_grad(): before = model(*args,flags).clone()
model.set_train_stage('depth')
assert not any(p.requires_grad for p in model.interface_adapters['rgb'].parameters())
with torch.no_grad(): after = model(*args,flags)
assert torch.equal(before,after)
print('PASS: real forward/backward, finite gradients, frozen base, and unchanged historical RGB output')
