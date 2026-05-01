import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import rotate   # for continuous rotation in pattern gen if needed
from .dataset import generate_connected_patterns   # fallback

LUT_PATH = 'outputs/lut_8bit.npy'

def generate_lut(n=256):
    from .dataset import generate_connected_patterns, generate_fem_dataset
    patterns = generate_connected_patterns(n * 5)   # over‑generate
    energies = generate_fem_dataset(patterns, parallel=True)
    # keep only patterns with positive specific energy
    keep = []
    for e, p in zip(energies, patterns):
        n_solid = np.sum(p)
        if n_solid > 0 and e > 0:
            keep.append((e/n_solid, p))
    # sort by specific energy and take top n
    keep.sort(key=lambda x: x[0], reverse=True)
    best_patterns = [p for _, p in keep[:n]]
    if len(best_patterns) < n:
        # fill with random connected if not enough
        best_patterns.extend(generate_connected_patterns(n - len(best_patterns)))
    os.makedirs('outputs', exist_ok=True)
    np.save(LUT_PATH, np.array(best_patterns))
    print(f"LUT saved with {n} high‑specific‑energy patterns.")
    return np.array(best_patterns)

def load_lut():
    if not os.path.exists(LUT_PATH):
        return generate_lut()
    return np.load(LUT_PATH)

def decode_8bit_to_48bit(bitlist_8):
    """Convert 8-bit list to 48-bit connected pattern using LUT."""
    lut = load_lut()
    idx = int(''.join(str(b) for b in bitlist_8), 2)
    return lut[idx % len(lut)].tolist()

def show_lattice_4x4(bitlist_48, filename='outputs/lattice_4x4.png'):
    os.makedirs('outputs', exist_ok=True)
    grid_size = 4
    n_layers = 3
    fig, axes = plt.subplots(1, n_layers, figsize=(12, 4))
    for l in range(n_layers):
        layer_bits = bitlist_48[l*grid_size*grid_size:(l+1)*grid_size*grid_size]
        grid = np.array(layer_bits).reshape(grid_size, grid_size)
        axes[l].imshow(grid, cmap='bone', vmin=0, vmax=1)
        axes[l].set_title(f'Layer {l+1}')
        axes[l].axis('off')
    plt.suptitle("Quantum‑Generated 4×4 Bouligand Metamaterial")
    plt.savefig(filename)
    plt.close()
    print(f"Lattice image saved to {filename}")

def export_stl_4x4(bitlist_48, filename='outputs/bouligand_4x4.stl'):
    from stl import mesh
    os.makedirs('outputs', exist_ok=True)
    combined = mesh.Mesh(np.zeros(0, dtype=mesh.Mesh.dtype))
    grid_size = 4
    n_layers = 3
    cell_size = 0.25
    layer_height = 0.2
    gap = 0.05
    for l in range(n_layers):
        for j in range(grid_size):
            for i in range(grid_size):
                idx = l*grid_size*grid_size + j*grid_size + i
                if bitlist_48[idx] == 1:
                    x = i * cell_size
                    y = j * cell_size
                    z = l * (layer_height + gap)
                    verts = np.array([
                        [x, y, z],
                        [x+cell_size, y, z],
                        [x+cell_size, y+cell_size, z],
                        [x, y+cell_size, z],
                        [x, y, z+layer_height],
                        [x+cell_size, y, z+layer_height],
                        [x+cell_size, y+cell_size, z+layer_height],
                        [x, y+cell_size, z+layer_height]
                    ])
                    faces = np.array([
                        [0,3,1],[1,3,2], [4,5,7],[5,6,7],
                        [0,1,5],[0,5,4], [1,2,6],[1,6,5],
                        [2,3,7],[2,7,6], [3,0,4],[3,4,7]
                    ])
                    cube = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
                    for k, f in enumerate(faces):
                        for v in range(3):
                            cube.vectors[k][v] = verts[f[v]]
                    combined = mesh.Mesh(np.concatenate([combined.data, cube.data]))
    combined.save(filename)
    print(f"STL exported to {filename}")