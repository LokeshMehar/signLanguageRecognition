import torch
from models.encoder import SignLangEncoder

# quick sanity check — make sure the model runs without crashing
B, T, D = 2, 180, 225

dummy_input = torch.randn(B, T, D)
dummy_mask  = torch.ones(B, T)

model = SignLangEncoder()
model.train()

output = model(dummy_input, dummy_mask)
print(f"Input:  ({B}, {T}, {D})")
print(f"Output: {output.shape}")
print("looks good")
