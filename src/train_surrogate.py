import numpy as np
import torch
from .dataset import generate_connected_patterns, generate_fem_dataset
from .surrogate import Surrogate
import os

def specific_energy(energy, bits):
    n_solid = np.sum(bits)
    return energy / n_solid if n_solid > 0 else 0.0

def train_surrogate(n_train=100000, model_path='outputs/surrogate.pth',
                    patterns_path='outputs/patterns_100k.npy',
                    energies_path='outputs/energies_100k.npy'):
    os.makedirs('outputs', exist_ok=True)

    if os.path.exists(patterns_path) and os.path.exists(energies_path):
        print(f"Loading existing dataset from {patterns_path} and {energies_path}")
        patterns = np.load(patterns_path).tolist()  # list of lists
        energies = np.load(energies_path)
    else:
        print(f"Generating {n_train} connected helicoidal patterns...")
        patterns = generate_connected_patterns(n_train)
        print("Running multi‑load FEM evaluations (parallel)...")
        energies = generate_fem_dataset(patterns, parallel=True)
        # Save for future reuse
        np.save(patterns_path, np.array(patterns))
        np.save(energies_path, energies)
        print(f"Dataset saved to {patterns_path} and {energies_path}")

    mask = np.isnan(energies) | np.isinf(energies)
    if mask.any():
        print(f"Removing {mask.sum()} invalid energies.")
        energies = energies[~mask]
        patterns = [p for i, p in enumerate(patterns) if not mask[i]]

    # Use specific energy
    y_raw = np.array([specific_energy(e, p) for e, p in zip(energies, patterns)])
    # Add tiny offset and log-transform to amplify differences
    y_log = np.log1p(y_raw)   # log1p(x) = log(1+x), stretches near‑zero region
    X = np.array(patterns)

    print("Training convolutional surrogate on log-specific energy...")
    surr = Surrogate(lr=0.001, epochs=400, batch_size=256)
    surr.train(X, y_log)

    torch.save(surr.model.state_dict(), model_path)
    np.savez('outputs/surrogate_norm.npz', mean=surr.y_mean, std=surr.y_std)
    print(f"Surrogate saved to {model_path}")
    return surr