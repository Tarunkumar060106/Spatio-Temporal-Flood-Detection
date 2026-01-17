import torch
import torch.nn as nn
import time

device = torch.device("cuda")

# Simulate large batch & model
batch_size = 512
features = 1024
hidden = 2048
layers = 6

model = nn.Sequential(
    nn.Linear(features, hidden),
    *[nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden)) for _ in range(layers)],
    nn.Linear(hidden, 1)
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# Fake data
X = torch.randn(batch_size, features, device=device)
y = torch.randn(batch_size, 1, device=device)

print("Starting GPU stress test...")

for step in range(200):
    optimizer.zero_grad()
    out = model(X)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print(f"Step {step}, Loss {loss.item():.4f}")

torch.cuda.synchronize()
print("Done.")
