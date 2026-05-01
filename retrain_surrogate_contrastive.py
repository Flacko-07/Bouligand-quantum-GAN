import numpy as np
import torch
from src.dataset import generate_connected_patterns, generate_fem_dataset
from src.surrogate import Surrogate
from src.utils import load_lut
import os

# Load the LUT patterns (good designs)
lut = load_lut()   # shape (256, 48)
print(f"Loaded {len(lut)} good patterns from LUT.")

# Generate bad patterns: random unconnected or low‑solid
bad_patterns = []
np.random.seed(999)
for _ in range(256):
    # create a random 48‑bit pattern that is likely disconnected
    bits = np.random.randint(0, 2, 48)
    # force at most 1 solid per layer to make it weak
    for layer in range(3):
        start = layer*16
        ones = np.where(bits[start:start+16] == 1)[0]
        if len(ones) > 1:
            # keep only one
            bits[start:start+16] = 0
            bits[start + np.random.choice(ones)] = 1
    bad_patterns.append(bits.tolist())

# Label good = log1p(specific energy from LUT?)
# We don't have energies for LUT patterns; we can compute quickly with FEM (only 256 patterns, fast)
print("Computing FEM for good patterns (256 patterns)...")
good_energies = generate_fem_dataset(lut, parallel=True)
good_specific = np.array([e / (np.sum(p) + 1e-9) if np.sum(p)>0 else 0.0 for e, p in zip(good_energies, lut)])
good_log = np.log1p(good_specific)

# Bad patterns: assign zero specific energy (log1p(0) = 0)
bad_log = np.zeros(len(bad_patterns))

# Combine
X = np.vstack([lut, np.array(bad_patterns)])
y = np.hstack([good_log, bad_log])

print("Training contrastive surrogate...")
surr = Surrogate(lr=0.001, epochs=300, batch_size=64)
surr.train(X, y)

torch.save(surr.model.state_dict(), 'outputs/surrogate.pth')
np.savez('outputs/surrogate_norm.npz', mean=surr.y_mean, std=surr.y_std)
print("Contrastive surrogate saved.")
