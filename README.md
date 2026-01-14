# Dynamic Temperature Prediction of Permanent Magnet Synchronous Motor (PMSM)

This repository contains the source code and experimental framework for my thesis: *"Dynamic Thermal Modeling of Permanent Magnet
Synchronous Motors using Physics-Informed Neural
Networks"*

## 📌 Overview

Thermal management in Battery Electric Vehicle (BEV) propulsion motors is critical for performance and longevity. This study investigates the effectiveness of **Physics-Informed Neural Networks (PINNs)** compared to traditional **Lumped Parameter Thermal Networks (LPTNs)** in predicting temperatures under realistic dynamic drive cycles.

## 📊 Dataset

The project utilizes the **Electric Motor Temperature (EMT) Dataset** from Kaggle, featuring over 140 hours of sensor recordings from a Permanent Magnet Synchronous Motor (PMSM).

### Input Features
The models leverage a high-resolution time series of the following physical inputs:

* **Electrical Signals:** Voltage and current components ($u_d, u_q, i_d, i_q$) in the d-q coordinate system.
* **Mechanical Dynamics:** Motor speed and torque, which drive friction and iron losses.
* **Thermal Environment:** Ambient and coolant temperatures acting as the system's thermal boundary conditions.

### Key Targets (Thermal Nodes)
The objective is to predict temperature at four critical locations:
* **Stator Components:** Winding, Yoke, and Tooth.
* **Rotor Component:** Permanent Magnet.

## 🚀 Getting Started

## Development Environment

- **Operating System:** Ubuntu 22.04 
- **Python Version:** 3.10.12  
- **GPU (Recommended):** NVIDIA CUDA-enabled GPU for faster training of PINN and FNN models

## Installation

1. Clone the repository:

```bash
git clone https://github.com/cbohwalli/Physics-Informed-Neural-Network-B.Sc-Thesis.git
cd Physics-Informed-Neural-Network-B.Sc-Thesis
```

2. Create and Activate Your Environment

```bash
pyenv install 3.10.12
pyenv virtualenv 3.10.12 thesis-env
pyenv activate thesis-env
```

3. Install Dependencies

```bash
pip install -r requirements.txt
```

4. Add Dataset
* Download the [Electric Motor Temperature dataset](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) from Kaggle.
* Place the .csv file in the data/raw folder

## 🛠 Usage Pipeline

To reproduce the experiments, follow this sequence:

1. **Data Preparation:** Adds new features.

```bash
python src/preprocessing/prepare_dataset.py
```

2. **Exploratory Analysis:** Run correlation studies to understand feature importance.

```bash
python analysis/correlation_all.py
```

```bash
python analysis/correlation_target.py
```

3. **Running Experiments:** Execute the scripts located in the `experiments/` folder.

```bash
# Run FNN gridsearch
python -m experiments.fnn_gridsearch

# Run PINN/FNN benchmark 
# (Toggle USE_PHYSICS = True/False in the script's main block)
python -m experiments.pinn_fnn_benchmark

# Run LPTN benchmark
python -m experiments.lptn_benchmark
```

## 📂 Project Structure

```
.
├── analysis
├── data
│   ├── processed
│   └── raw   
├── experiments
├── results
│   ├── predictions
│   ├── saved_fnn
│   ├── saved_pinn
│   └── transient_response
└── src
    ├── models
    │   ├── FNN
    │   ├── LPTN
    │   └── PINN
    ├── preprocessing
    └── utilities
```