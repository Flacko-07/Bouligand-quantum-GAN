import numpy as np
from pyqpanda3.core import QCircuit, QProg, CPUQVM, RX, RY, CNOT, measure

class QuantumLatentGenerator:
    def __init__(self, n_qubits=8, depth=3):
        self.n_qubits = n_qubits
        self.depth = depth
        self.n_params = n_qubits * depth * 2
        self.qvm = CPUQVM()

    def build_circuit(self, params):
        circuit = QCircuit()
        idx = 0
        for _ in range(self.depth):
            for q in range(self.n_qubits):
                circuit.append(RX(q, params[idx])); idx += 1
                circuit.append(RY(q, params[idx])); idx += 1
            for q in range(self.n_qubits - 1):
                circuit.append(CNOT(q, q+1))
        return circuit

    def sample(self, params, shots=1):
        circuit = self.build_circuit(params)
        prog = QProg()
        prog.append(circuit)
        for q in range(self.n_qubits):
            prog.append(measure(q, q))
        self.qvm.run(prog, shots)
        result = self.qvm.result()
        counts = result.get_counts()
        best = max(counts, key=counts.get) if counts else '0'*self.n_qubits
        return [int(b) for b in best]