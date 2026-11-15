# HA-23: Optimizer Benchmarking Study

A comparative study and benchmarking analysis of first-order optimization algorithms in Deep Learning:
**SGD**, **Momentum**, **Nesterov Accelerated Gradient (NAG)**, **AdaGrad**, **RMSProp**, and **Adam**.

This project contains two complementary components:
1. **Algorithmic Foundation (`optimizers_code/`)**: Pure Python implementations (zero third-party dependencies) of all six optimizers evaluated on a non-convex benchmark objective function (Rosenbrock surface).
2. **Empirical Deep Learning Benchmarking (`Benchmarking/`)**: Multi-seed neural network training on tabular data (`Churn_Modelling.csv`) tracking convergence rates, loss dynamics, generalization performance, and learning-rate sensitivity.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Optimizers Evaluated](#optimizers-evaluated)
- [Part 1: Pure Python Algorithmic Demonstrations](#part-1-pure-python-algorithmic-demonstrations)
- [Part 2: Empirical Benchmarking Study](#part-2-empirical-benchmarking-study)
  - [Dataset](#dataset)
  - [Model Architecture & Training Setup](#model-architecture--training-setup)
  - [Experimental Results](#experimental-results)
- [Key Insights & Findings](#key-insights--findings)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Team Members](#team-members)

---

## Project Overview

Optimization algorithms dictate convergence speed, training stability, and generalization quality in deep neural networks. This study analyzes the progression from basic gradient descent to momentum-based and adaptive-moment learning methods.

- **Topic**: HA-23: Optimizer Benchmarking Study
- **Algorithms**: SGD, Momentum, NAG, AdaGrad, RMSProp, Adam
- **Primary Metrics**:
  - Convergence Speed (epochs to target training/validation loss)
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
| **NAG** | Accelerated (Lookahead) | $g_t = \nabla f(\theta_t - \beta v_t)$, $\quad v_{t+1} = \beta v_t + \alpha g_t$ | $\alpha, \beta=0.9$ |
| **AdaGrad** | Adaptive Learning Rate | $G_t = G_{t-1} + g_t^2$, $\quad \theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{G_t + \epsilon}} g_t$ | $\alpha, \epsilon=10^{-8}$ |
| **RMSProp** | Adaptive Learning Rate | $s_t = \beta s_{t-1} + (1-\beta) g_t^2$, $\quad \theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{s_t + \epsilon}} g_t$ | $\alpha, \beta=0.9, \epsilon=10^{-8}$ |
| **Adam** | Adaptive Moments | $m_t$ (1st moment) + $v_t$ (2nd moment) with bias correction | $\alpha, \beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$ |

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
- **`rosenbrock_trajectories.png`**: Visualizes optimizer trajectories over contour lines.
- **`rosenbrock_loss_curve.png`**: Log-scale loss decay across steps.

---

## Part 2: Empirical Benchmarking Study

Located in `Benchmarking/` (executed in `dl-ha.ipynb`).

### Dataset
- **Name**: `Churn_Modelling.csv`
- **Samples**: 10,000 rows
- **Target**: `Exited` (Binary classification: customer churn)
- **Features**: 11 numerical/categorical attributes after removing identifiers (`RowNumber`, `CustomerId`, `Surname`)
- **Preprocessing**: One-hot encoding for categorical variables (`Geography`, `Gender`), `StandardScaler` for continuous variables, and stratified 80/20 train/test split.

### Model Architecture & Training Setup
- **Architecture**: Multi-Layer Perceptron (MLP)
  - `Input (11) -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(16) -> ReLU -> Linear(1)`
- **Loss Function**: `BCEWithLogitsLoss`
- **Batch Size**: 64
- **Epochs**: 100
- **Validation**: Stratified train/val/test splits evaluated over **5 independent random seeds** with identical weight initialization per run.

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

---

## Key Insights & Findings

1. **Convergence Speed**:
   - **Adam & RMSProp** reach target loss thresholds the fastest ($\approx 2$ epochs), driven by coordinate-wise adaptive scaling.
   - **SGD** exhibits the slowest linear convergence ($54$ epochs to reach validation loss $\le 0.36$).
2. **Momentum vs. NAG**:
   - Both **Momentum** and **NAG** accelerate training dramatically over vanilla SGD ($6.8$ and $6.6$ epochs vs $54$ epochs). NAG provides slightly smoother trajectory control due to lookahead gradient estimation.
3. **Generalization & Overfitting**:
   - Fast training loss reduction does not guarantee superior generalization. Without early stopping, aggressive adaptive optimizers (Adam, RMSProp at $\alpha=0.01$) experience validation loss degradation later in training due to overfitting.
   - **AdaGrad** and checkpointed **NAG/Momentum** achieve top F1 ($0.6061$) and ROC-AUC ($0.8640$) scores.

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
