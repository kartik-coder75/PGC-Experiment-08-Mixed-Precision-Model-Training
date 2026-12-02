import torch
from lab_common import Net, IN_CH, train_x, device

model = Net(IN_CH).to(device)
with torch.autocast("cuda", dtype=torch.float16):
    out = model(train_x[:8])

print("Weights are stored in :", next(model.parameters()).dtype)
print("Output is computed in :", out.dtype)