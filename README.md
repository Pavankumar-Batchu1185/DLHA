# HA-23: Optimizer Benchmarking Study

A comparative study and benchmarking analysis of first-order optimization algorithms in Deep Learning:
**SGD**, **Momentum**, **Nesterov Accelerated Gradient (NAG)**, **AdaGrad**, **RMSProp**, and **Adam**.

This project contains two complementary components:
1. **Algorithmic Foundation (`optimizers_code/`)**: Pure Python implementations (zero third-party dependencies, standard library only) of all six optimizers evaluated on a non-convex benchmark objective function (Rosenbrock surface).
2. **Empirical Deep Learning Benchmarking (`Benchmarking/`)**: Multi-seed neural network training on tabular data (`Churn_Modelling.csv`) tracking convergence rates, loss dynamics, generalization performance, and learning-rate sensitivity across controlled experiments.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Optimizers Evaluated](#optimizers-evaluated)
- [Part 1: Pure Python Algorithmic Demonstrations](#part-1-pure-python-algorithmic-demonstrations)
- [Part 2: Empirical Benchmarking Study](#part-2-empirical-benchmarking-study)
  - [Dataset & Data Split](#dataset--data-split)
  - [Model Architecture & Training Setup](#model-architecture--training-setup)
  - [Experimental Results](#experimental-results)
- [Key Insights & Findings](#key-insights--findings)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Team Members](#team-members)

---

## Project Overview

Optimization algorithms dictate convergence speed, training stability, and generalization quality in deep neural networks. This study analyzes the progression from basic gradient descent to momentum-based acceleration and adaptive-moment learning methods.

- **Topic**: HA-23: Optimizer Benchmarking Study
- **Algorithms**: SGD, Momentum, NAG, AdaGrad, RMSProp, Adam
- **Primary Metrics**:
  - Convergence Speed (epochs to target training/validation loss thresholds)
  - Loss vs. Epoch trajectories (Training Loss, Validation Loss)
  - Generalization (Test Accuracy, F1 Score, ROC-AUC, Overfitting Gap)
  - Learning Rate Sensitivity across algorithms

---

## Repository Structure

```text
DL HA/
├── Benchmarking/
│   ├── dl-ha.ipynb                    # Comprehensive Jupyter notebook with full benchmarking pipeline
│   ├── v1 results/                    # Initial single-run trial outputs
│   ├── v2 results/                    # Secondary validation comparison outputs
│   └── v3 results/                    # Final multi-seed benchmark artifacts (5 random seeds)
│       ├── epoch_curves_long.csv      # Per-epoch loss/accuracy metrics across seeds
│       ├── summary_mean_std.csv       # Mean ± Std test metrics, F1, ROC-AUC, best epochs
│       ├── per_run_results.csv        # Detailed per-run metrics across all seeds
│       ├── lr_search_summary.csv      # Grid-search summary across candidate learning rates
│       ├── fig_A_fixed_lr_loss_curves.png
│       ├── fig_B_tuned_lr_loss_curves.png
│       ├── fig_convergence_speed.png
│       ├── fig_test_performance.png
│       ├── fig_overfitting_gap.png
│       └── fig_lr_sensitivity.png
│
├── Datasets/
│   ├── Churn_Modelling.csv            # Primary tabular benchmark dataset (10,000 samples)
│   ├── Credit_Card_Applications.csv
│   ├── Google_Stock_Price_Train.csv
│   └── Google_Stock_Price_Test.csv
│
├── optimizers_code/
│   ├── benchmark_function.py          # Pure Python Rosenbrock loss and analytical gradients
│   ├── sgd.py                         # Pure Python SGD update rule
│   ├── momentum.py                    # Pure Python Momentum update rule
│   ├── nag.py                         # Pure Python NAG lookahead update rule
│   ├── adagrad.py                     # Pure Python AdaGrad adaptive update rule
│   ├── rmsprop.py                     # Pure Python RMSProp moving-average update rule
│   ├── adam.py                        # Pure Python Adam (1st & 2nd moment + bias correction)
│   ├── plot_all.py                    # Trajectory & loss curve generator
│   ├── rosenbrock_trajectories.png    # 2D contour trajectory plot
│   └── rosenbrock_loss_curve.png      # Loss convergence on Rosenbrock function
│
├── .gitignore                         # Standard Python, ML, and environment ignores
├── requirements.txt                   # Complete dependencies for reproducing experiments
└── README.md                          # Project documentation
```

---

## Optimizers Evaluated

| Optimizer | Type | Update Concept | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **SGD** | First-Order | $\theta_{t+1} = \theta_t - \alpha g_t$ | $\alpha$ (Learning Rate) |
| **Momentum** | Accelerated | $v_{t+1} = \beta v_t + g_t$, $\quad \theta_{t+1} = \theta_t - \alpha v_{t+1}$ | $\alpha, \beta=0.9$ |
| **NAG** | Accelerated (Lookahead) | $g_t = \nabla f(\theta_t - \alpha \beta v_t)$, $\quad v_{t+1} = \beta v_t + g_t$, $\quad \theta_{t+1} = \theta_t - \alpha v_{t+1}$ | $\alpha, \beta=0.9$ |
| **AdaGrad** | Adaptive Learning Rate | $G_t = G_{t-1} + g_t^2$, $\quad \theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{G_t} + \epsilon} g_t$ | $\alpha, \epsilon=10^{-8}$ |
| **RMSProp** | Adaptive Learning Rate | $s_t = \rho s_{t-1} + (1-\rho) g_t^2$, $\quad \theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{s_t} + \epsilon} g_t$ | $\alpha, \rho=0.9 \text{ (scratch) / } 0.99 \text{ (PyTorch)}, \epsilon=10^{-8}$ |
| **Adam** | Adaptive Moments | $m_t$ (1st moment) + $v_t$ (2nd raw moment) with bias corrections $\hat{m}_t, \hat{v}_t$ | $\alpha, \beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$ |

> **Note on Optimization Regimes:**
> - In **Part 1 (`optimizers_code/`)**, optimization is **deterministic gradient descent** evaluated on an exact continuous mathematical function (Rosenbrock) using full analytical gradients ($g_t = \nabla f(\theta_t)$).
> - In **Part 2 (`Benchmarking/`)**, optimization is **stochastic mini-batch gradient descent** on neural network weights where gradients ($g_t = \nabla_{\theta} \mathcal{L}_{\mathcal{B}}(\theta_t)$) are computed over shuffled batches of size 64.

---

## Part 1: Pure Python Algorithmic Demonstrations

Located in `optimizers_code/`. Each optimizer is implemented from scratch using **pure Python standard libraries (`math`, lists, floats)** without NumPy or third-party frameworks.

- **Benchmark Function**: Rosenbrock Function ("Banana valley"):
  $$f(x, y) = (1 - x)^2 + 100(y - x^2)^2$$
  Global minimum at $(1.0, 1.0)$ with $f(1, 1) = 0$.
- **Fair Testing Conditions**:
  - Starting point: $\theta_0 = (-1.0, 1.0)$
  - Shared baseline learning rate: $\alpha = 0.001$
  - Centralized in `benchmark_function.py` for direct modular imports

### Visual Outputs
- **`rosenbrock_trajectories.png`**: Visualizes optimizer trajectories over contour lines for the first 200 steps and full 2,000 steps.
- **`rosenbrock_loss_curve.png`**: Log-scale loss decay across 2,000 steps.
- **Rosenbrock Results Summary (2,000 steps at $\alpha=0.001$):**
  - **Momentum:** Final loss $\approx 9.0 \times 10^{-9}$ (reaches $(1.0, 1.0)$)
  - **NAG:** Final loss $\approx 9.8 \times 10^{-9}$ (reaches $(1.0, 1.0)$)
  - **RMSProp:** Final loss $\approx 0.070$
  - **SGD:** Final loss $\approx 0.074$
  - **Adam:** Final loss $\approx 0.123$
  - **AdaGrad:** Final loss $\approx 3.79$ (step size decays prematurely)

---

## Part 2: Empirical Benchmarking Study

Located in `Benchmarking/` (executed in `dl-ha.ipynb`).

### Dataset & Data Split
- **Dataset**: `Churn_Modelling.csv` (10,000 bank customer records)
- **Target**: `Exited` (Binary classification: customer churn, 20.37% positive rate; majority class baseline = 79.67%)
- **Features**: 11 numerical and one-hot encoded attributes after removing non-predictive identifiers (`RowNumber`, `CustomerId`, `Surname`).
- **Data Partition**: **Stratified 70 / 15 / 15 split**
  - **Training Set**: 7,000 samples
  - **Validation Set**: 1,500 samples (used for early stopping / checkpoint selection and hyperparameter tuning)
  - **Test Set**: 1,500 samples (evaluated strictly once at the end)
- **Feature Scaling**: `StandardScaler` fitted solely on training rows and transformed onto validation and test folds.

### Model Architecture & Training Setup
- **Architecture**: Multi-Layer Perceptron (MLP)
  - `Input (11) -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(16) -> ReLU -> Linear(1)`
- **Loss Function**: `BCEWithLogitsLoss`
- **Batch Size**: 64
- **Epochs**: 100
- **Validation Protocol**: Evaluated over **5 independent random seeds** (Seeds 0–4). For each seed, all optimizers start from identical initial weights and see the same mini-batch sequences.

### Experimental Results (5-Seed Summary)

#### Experiment A: Fixed Learning Rate ($\alpha = 0.01$)
| Optimizer | Final Train Loss | Best Val Loss | Epochs to Val $\le 0.36$ | Test Acc % (Best Ckpt) | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGD** | $0.3388 \pm 0.0034$ | $0.3306 \pm 0.0015$ | $54.0 \pm 8.0$ | $86.35 \pm 0.27$ | $0.5788 \pm 0.0128$ | $0.8608 \pm 0.0028$ |
| **Momentum** | $0.2591 \pm 0.0030$ | $0.3244 \pm 0.0019$ | $6.8 \pm 0.8$ | $86.53 \pm 0.32$ | $0.5892 \pm 0.0112$ | $0.8610 \pm 0.0040$ |
| **NAG** | $0.2530 \pm 0.0057$ | $0.3231 \pm 0.0020$ | $6.6 \pm 0.9$ | $86.59 \pm 0.19$ | $0.5879 \pm 0.0088$ | $0.8590 \pm 0.0036$ |
| **AdaGrad** | $0.3080 \pm 0.0042$ | $0.3259 \pm 0.0019$ | $3.6 \pm 0.9$ | **86.87 ± 0.32** | **0.6061 ± 0.0091** | **0.8640 ± 0.0024** |
| **RMSProp** | $0.2003 \pm 0.0102$ | $0.3278 \pm 0.0023$ | **1.6 ± 0.5** | $86.27 \pm 0.40$ | $0.5636 \pm 0.0090$ | $0.8588 \pm 0.0047$ |
| **Adam** | **0.1982 ± 0.0102** | **0.3224 ± 0.0039** | $2.0 \pm 0.0$ | $86.53 \pm 0.29$ | $0.5798 \pm 0.0176$ | $0.8600 \pm 0.0022$ |

#### Experiment B: Tuned Learning Rate Grid Search
Learning rates selected by 2-seed validation grid search over 60 epochs:
- **SGD** ($\alpha = 0.03$): Test Acc = $86.45 \pm 0.14\%$, F1 = $0.5952 \pm 0.0063$, ROC-AUC = $0.8603 \pm 0.0034$
- **Momentum** ($\alpha = 0.03$): Test Acc = $86.83 \pm 0.27\%$, F1 = $0.6006 \pm 0.0136$, ROC-AUC = $0.8583 \pm 0.0037$
- **NAG** ($\alpha = 0.01$): Test Acc = $86.59 \pm 0.19\%$, F1 = $0.5879 \pm 0.0088$, ROC-AUC = $0.8590 \pm 0.0036$ (grid search kept $\alpha=0.01$)
- **AdaGrad** ($\alpha = 0.03$): Test Acc = $86.65 \pm 0.33\%$, F1 = $0.5903 \pm 0.0066$, ROC-AUC = $0.8615 \pm 0.0032$
- **RMSProp** ($\alpha = 0.01$): Test Acc = $86.27 \pm 0.40\%$, F1 = $0.5636 \pm 0.0090$, ROC-AUC = $0.8588 \pm 0.0047$ (grid search kept $\alpha=0.01$)
- **Adam** ($\alpha = 0.01$): Test Acc = $86.53 \pm 0.29\%$, F1 = $0.5798 \pm 0.0176$, ROC-AUC = $0.8600 \pm 0.0022$ (grid search kept $\alpha=0.01$)

---

## Key Insights & Findings

1. **Convergence Speed**:
   - **Adam & RMSProp** reach target loss thresholds fastest ($\approx 2$ epochs), driven by coordinate-wise adaptive scaling.
   - **Momentum and NAG** cut vanilla SGD's 54 epochs down to under 7 epochs, demonstrating that velocity accumulation provides the largest single efficiency leap.
2. **Generalization & Overfitting**:
   - Fast training loss reduction does not guarantee superior generalization. Without early stopping, aggressive adaptive optimizers (Adam, RMSProp at $\alpha=0.01$) exhibit steep validation loss rises after epochs 7–11 (overfitting gap $\approx 0.47 - 0.48$).
   - Best-validation checkpointing is critical: all six optimizers achieve test accuracies between **86.3% and 86.9%** (a narrow 0.6 percentage point margin), comfortably above the 79.67% majority baseline.
3. **Problem-Dependent Optimizer Behavior**:
   - On the 2D Rosenbrock ravine, Momentum and NAG easily reach the minimum while Adam and RMSProp settle mid-valley.
   - On the multi-layer neural network, Adam and RMSProp converge fastest due to disparate layer gradient scales.
4. **Practical Optimizer Selection**:
   - **Quick Prototyping / Default Baseline**: **Adam** (fast initial progress, tolerant across learning rates).
   - **Tuned Production Models**: **Momentum / NAG** with hyperparameter tuning and learning rate scheduling.
   - **Tabular / Sparse Features**: **AdaGrad** (step-decay acts as natural regularization; lowest overfitting gap of 0.02).
   - **Mandatory Workflow Practice**: Implement **early stopping / validation checkpointing** regardless of optimizer choice.

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone <repo-url>
cd "DL HA"
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv dlenv
dlenv\Scripts\activate

# Linux / macOS
python3 -m venv dlenv
source dlenv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## How to Run

### Running Pure Python Optimizers (Part 1)
Run any optimizer individually:
```bash
python optimizers_code/sgd.py
python optimizers_code/momentum.py
python optimizers_code/nag.py
python optimizers_code/adagrad.py
python optimizers_code/rmsprop.py
python optimizers_code/adam.py
```

To plot the 2D Rosenbrock trajectory and loss curves:
```bash
python optimizers_code/plot_all.py
```

### Running the Full Deep Learning Benchmark (Part 2)
Launch Jupyter Notebook and open `dl-ha.ipynb`:
```bash
jupyter notebook Benchmarking/dl-ha.ipynb
```
Execute all cells to reproduce the learning rate grid search, multi-seed training loops, statistical analysis, and plot exports in `Benchmarking/v3 results/`.

---

## Team Members
- **Assignment**: Home Assignment 23 (HA-23)
- **Course**: Deep Learning (Sem 7)
- **Team Size**: 4 members
