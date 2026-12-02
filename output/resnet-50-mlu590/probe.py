import torch
from up.runtime import setup_runtime

runtime = setup_runtime({'runtime': {'platform': 'cambricon_mlu'}})
runtime.set_device(0)
device = runtime.device
value = torch.ones(2, device=device, requires_grad=True)
value.square().sum().backward()
runtime.module.synchronize()
torch.testing.assert_close(value.grad.cpu(), torch.full((2,), 2.0))
print('Device probe passed', device, runtime.dist_backend, torch.__version__, flush=True)
model = torch.nn.Linear(8, 4).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scaler = runtime.amp.GradScaler(init_scale=32.)
x = torch.ones((4, 8), device=device)
before = model.weight.detach().clone()
with runtime.amp.autocast(enabled=True):
    output = model(x)
    assert output.dtype == torch.float16
    loss = output.sum()
scaler.scale(loss * float('inf')).backward()
scaler.step(optimizer)
scaler.update()
torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
assert scaler.get_scale() < 32.
restored = runtime.amp.GradScaler()
restored.load_state_dict(scaler.state_dict())
assert restored.state_dict() == scaler.state_dict()
optimizer.zero_grad()
with runtime.amp.autocast(enabled=True):
    loss = model(x).sum()
restored.scale(loss).backward()
restored.step(optimizer)
restored.update()
assert not torch.equal(model.weight, before)
print('FP16 autocast, overflow skip, scaler restore and finite SGD update passed', flush=True)
