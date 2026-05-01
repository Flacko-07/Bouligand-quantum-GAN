A **quantum‑classical pipeline** that generates **physically‑connected, helicoidally‑twisted metamaterials** inspired by the mantis shrimp’s dactyl club.  
Trained on 100,000 multi‑load Finite Element simulations, the system uses a variational quantum circuit (8 qubits) as a latent generator, a convolutional neural network surrogate, and a high‑performance lookup table to discover efficient 4×4×3 Bouligand lattices.

## ✨ Highlights

- **Custom 3D voxel FEM solver** (compression + shear) in pure NumPy/SciPy  
- **100,000 connected helicoidal patterns** with continuous twist angles  
- **3D ConvNet surrogate** predicting log‑specific energy (energy per solid voxel)  
- **8‑qubit quantum latent generator** (pyQPanda3 / CPUQVM) with SPSA optimisation  
- **LUT‑based decoder** guarantees layer‑to‑layer connectivity and high quality  
- **End‑to‑end verification** – final design validated by real FEM  
- **Exports STL** ready for 3D printing  

## 📂 Project Structure
bouligand_gan/
├── src/
│ ├── fem_solver_4x4.py # Voxel FEM (compression & shear)
│ ├── dataset.py # Helicoidal pattern generation & FEM labelling
│ ├── surrogate.py # 3D ConvNet surrogate model
│ ├── quantum_latent.py # 8‑qubit variational circuit
│ ├── utils.py # LUT, visualisation, STL export
│ ├── train_surrogate.py # Dataset creation & surrogate training
│ └── optimize.py # SPSA quantum‑latent optimisation
├── outputs/ # Saved models, images, STL files
├── run.py # Master pipeline script
└── requirements.txt

text

## 🚀 Quick Start

### Prerequisites
- Python 3.9 – 3.12
- Arch Linux (or any Linux/macOS; Windows via WSL)
- [pyQPanda3](https://qcloud.originqc.com.cn/) installed (`pip install pyqpanda3`)

### Installation

```bash
# Create a virtual environment
python -m venv quantum_env
source quantum_env/bin/activate

# Install dependencies
pip install -r requirements.txt