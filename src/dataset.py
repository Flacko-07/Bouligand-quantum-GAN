import numpy as np
import multiprocessing
from joblib import Parallel, delayed
from scipy.ndimage import rotate
from .fem_solver_4x4 import combined_strain_energy

def _rotate_continuous(base_pattern, angle_deg):
    """Rotate a 2D binary pattern by a continuous angle, preserving connectivity."""
    rotated = rotate(base_pattern.astype(float), angle_deg, reshape=False, order=1)
    return (rotated > 0.5).astype(int)

def generate_one_connected_pattern(grid_size=4, n_layers=3, twist_angle=25):
    """Generate a 3‑layer helicoidal pattern with continuous twist."""
    density = 0.4
    layer0 = (np.random.rand(grid_size, grid_size) < density).astype(int)
    layers = [layer0]
    current_angle = 0.0
    for _ in range(1, n_layers):
        current_angle += twist_angle
        base = (np.random.rand(grid_size, grid_size) < density).astype(int)
        rotated = _rotate_continuous(base, current_angle)
        # Shift to ensure at least one overlapping voxel with previous layer
        prev = layers[-1]
        best_shift = (0,0)
        max_overlap = 0
        for dx in range(-1,2):
            for dy in range(-1,2):
                shifted = np.roll(np.roll(rotated, dx, axis=1), dy, axis=0)
                overlap = np.sum(shifted & prev)
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_shift = (dx, dy)
        shifted = np.roll(np.roll(rotated, best_shift[0], axis=1), best_shift[1], axis=0)
        layers.append(shifted)
    flat = np.concatenate([l.flatten() for l in layers])
    return flat.tolist()

def generate_connected_patterns(n, grid_size=4, n_layers=3):
    return [generate_one_connected_pattern(grid_size, n_layers) for _ in range(n)]

def generate_fem_dataset(patterns, parallel=True):
    """Run combined FEM on all patterns, return energies."""
    n = len(patterns)
    if parallel:
        n_jobs = multiprocessing.cpu_count()
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(combined_strain_energy)(p) for p in patterns
        )
    else:
        results = [combined_strain_energy(p) for p in patterns]
    return np.array(results)