import numpy as np
import torch
from pyqpanda3.core import QProg, measure
from .quantum_latent import QuantumLatentGenerator
from .surrogate import Surrogate
from .utils import load_lut, decode_8bit_to_48bit

def spsa_optimize(loss_func, init_params, max_iter=200, a=0.1, c=0.01, alpha=0.602, gamma=0.101):
    """SPSA optimizer for noisy quantum evaluations."""
    params = init_params.copy()
    A = max_iter * 0.1
    for k in range(1, max_iter+1):
        ak = a / (k + A)**alpha
        ck = c / k**gamma
        delta = np.random.choice([-1,1], size=params.shape)
        loss_plus = loss_func(params + ck * delta)
        loss_minus = loss_func(params - ck * delta)
        g = (loss_plus - loss_minus) / (2 * ck * delta)
        params -= ak * g
        if k % 20 == 0:
            print(f"SPSA iter {k}, loss = {loss_func(params):.6f}")
    return params

def optimize(surrogate_path='outputs/surrogate.pth', norm_path='outputs/surrogate_norm.npz'):
    surr = Surrogate()
    surr.model.load_state_dict(torch.load(surrogate_path))
    norm = np.load(norm_path)
    surr.y_mean = norm['mean']
    surr.y_std = norm['std']

    _ = load_lut()  # ensure LUT exists

    gen = QuantumLatentGenerator(n_qubits=8, depth=3)

    def loss(params):
        circuit = gen.build_circuit(params)
        prog = QProg()
        prog.append(circuit)
        for q in range(8):
            prog.append(measure(q, q))
        gen.qvm.run(prog, 1024)
        counts = gen.qvm.result().get_counts()
        total = sum(counts.values())
        if total == 0:
            return 0.0

        probs = {bitstr: count/total for bitstr, count in counts.items()}
        energies = []
        for bitstr, prob in probs.items():
            bit8 = [int(b) for b in bitstr]
            pattern_48 = decode_8bit_to_48bit(bit8)
            # surrogate predicts log(1+specific_energy)
            energy = surr.score(pattern_48)
            energies.append((energy, prob))

        # Maximum predicted energy (we want high potential designs)
        max_energy = max(e for e, p in energies)
        # Expected energy
        expected_energy = sum(e * p for e, p in energies)
        # Entropy of distribution (to avoid collapse)
        entropy = -sum(p * np.log(p+1e-9) for e, p in energies)

        # Combine: maximize max_energy + 0.1*expected + 0.05*entropy
        return -(max_energy + 0.1 * expected_energy + 0.05 * entropy)

    print("Starting quantum optimization with SPSA...")
    np.random.seed(42)
    init_params = np.zeros(gen.n_params)
    init_params += np.random.uniform(-0.05, 0.05, gen.n_params)

    best_params = spsa_optimize(loss, init_params, max_iter=200)

    # final best design
    circuit = gen.build_circuit(best_params)
    prog = QProg()
    prog.append(circuit)
    for q in range(8):
        prog.append(measure(q, q))
    gen.qvm.run(prog, 4096)
    final_counts = gen.qvm.result().get_counts()
    best_bit8 = max(final_counts, key=final_counts.get)
    best_bit8 = [int(b) for b in best_bit8]
    best_pattern = decode_8bit_to_48bit(best_bit8)
    predicted_energy = surr.score(best_pattern)

    from .fem_solver_4x4 import combined_strain_energy
    real_energy = combined_strain_energy(best_pattern)

    print(f"Optimised 8-bit code: {best_bit8}")
    print(f"Predicted energy: {predicted_energy:.6f}")
    print(f"Real multi‑load FEM energy: {real_energy:.6f}")
    print("Selecting best design from entire LUT...")
    lut = load_lut()
    all_scores = surr.predict(lut)   # (256,)
    best_idx = np.argmax(all_scores)
    best_pattern = lut[best_idx].tolist()
    predicted_energy = all_scores[best_idx]
    real_energy = combined_strain_energy(best_pattern)
    print(f"Best LUT index: {best_idx}, score: {predicted_energy:.6f}")
    print(f"Real multi‑load FEM energy: {real_energy:.6f}")
    return best_pattern