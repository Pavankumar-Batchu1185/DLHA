import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Point matplotlib config to a writable temp dir
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "matplotlib_cache")

from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR

# ─────────────────────────────────────────────────────────────
# Rigorous Benchmarking: Identical baseline parameters
# ─────────────────────────────────────────────────────────────
STEPS = 2000
LR = DEFAULT_LR
BETA = 0.9
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

def run_sgd():
    theta = np.array(START_POINT, dtype=float)
    path = [theta.copy()]
    for _ in range(STEPS):
        g = np.array(gradient(*theta), dtype=float)
        theta -= LR * g
        path.append(theta.copy())
    return np.array(path)

def run_momentum():
    theta = np.array(START_POINT, dtype=float)
    v = np.zeros(2, dtype=float)
    path = [theta.copy()]
    for _ in range(STEPS):
        g = np.array(gradient(*theta), dtype=float)
        v = BETA * v + g
        theta -= LR * v
        path.append(theta.copy())
    return np.array(path)

def run_nag():
    theta = np.array(START_POINT, dtype=float)
    v = np.zeros(2, dtype=float)
    path = [theta.copy()]
    for _ in range(STEPS):
        lookahead = theta - BETA * v
        g = np.array(gradient(*lookahead), dtype=float)
        v = BETA * v + LR * g
        theta -= v
        path.append(theta.copy())
    return np.array(path)

def run_adagrad():
    theta = np.array(START_POINT, dtype=float)
    G = np.zeros(2, dtype=float)
    path = [theta.copy()]
    for _ in range(STEPS):
        g = np.array(gradient(*theta), dtype=float)
        G += g**2
        theta -= (LR / (np.sqrt(G) + EPS)) * g
        path.append(theta.copy())
    return np.array(path)

def run_rmsprop():
    theta = np.array(START_POINT, dtype=float)
    s = np.zeros(2, dtype=float)
    path = [theta.copy()]
    for _ in range(STEPS):
        g = np.array(gradient(*theta), dtype=float)
        s = BETA * s + (1.0 - BETA) * g**2
        theta -= (LR / (np.sqrt(s) + EPS)) * g
        path.append(theta.copy())
    return np.array(path)

def run_adam():
    theta = np.array(START_POINT, dtype=float)
    m, v = np.zeros(2, dtype=float), np.zeros(2, dtype=float)
    path = [theta.copy()]
    for t in range(1, STEPS + 1):
        g = np.array(gradient(*theta), dtype=float)
        m = BETA1 * m + (1.0 - BETA1) * g
        v = BETA2 * v + (1.0 - BETA2) * g**2
        m_hat = m / (1.0 - BETA1**t)
        v_hat = v / (1.0 - BETA2**t)
        theta -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        path.append(theta.copy())
    return np.array(path)

# Run simulations
optimizers = {
    "SGD": run_sgd(),
    "Momentum": run_momentum(),
    "NAG": run_nag(),
    "AdaGrad": run_adagrad(),
    "RMSProp": run_rmsprop(),
    "Adam": run_adam(),
}

colors = {
    "SGD": "#e74c3c",
    "Momentum": "#e67e22",
    "NAG": "#f1c40f",
    "AdaGrad": "#1abc9c",
    "RMSProp": "#3498db",
    "Adam": "#9b59b6",
}

# 1. Trajectory Plots
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle(f"Optimizer Trajectories (Fair Benchmark: Identical Initial Point & LR={LR})\n"
             r"$f(x,y) = (1-x)^2 + 100(y-x^2)^2$  |  Start: $(-1, 1)$  →  Minimum: $(1, 1)$",
             fontsize=13, fontweight='bold')

x_range = np.linspace(-1.5, 1.5, 300)
y_range = np.linspace(-0.5, 2.0, 300)
X, Y = np.meshgrid(x_range, y_range)
Z = loss(X, Y)

for ax, title, step_limit in [(axes[0], "First 200 Steps (Initial Response)", 200),
                              (axes[1], f"All {STEPS} Steps (Full Convergence)", STEPS)]:
    ax.contourf(X, Y, np.log1p(Z), levels=50, cmap="YlOrBr", alpha=0.85)
    ax.contour(X, Y, np.log1p(Z), levels=20, colors='white', linewidths=0.3, alpha=0.4)

    for name, path in optimizers.items():
        p = path[:step_limit + 1]
        ax.plot(p[:, 0], p[:, 1], color=colors[name], linewidth=1.8, label=name, alpha=0.9)
        ax.plot(p[-1, 0], p[-1, 1], 'o', color=colors[name], markersize=5, markeredgecolor='white')

    ax.plot(*START_POINT, 'k^', markersize=10, label="Start (−1, 1)", zorder=5)
    ax.plot(1, 1, 'w*', markersize=14, label="Minimum (1, 1)", zorder=5, markeredgecolor='black')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.5, 2.0)
    ax.legend(fontsize=9, loc='upper left', framealpha=0.9)

plt.tight_layout()
plt.savefig("rosenbrock_trajectories.png", dpi=150, bbox_inches='tight')
plt.close()

# 2. Loss vs Steps
plt.figure(figsize=(10, 5))
for name, path in optimizers.items():
    losses = [loss(p[0], p[1]) for p in path]
    plt.plot(losses, color=colors[name], linewidth=2, label=name)

plt.yscale("log")
plt.title(f"Fair Benchmark: Loss vs Steps across Optimizers (Identical LR={LR})", fontsize=13)
plt.xlabel("Step", fontsize=11)
plt.ylabel("Loss (log scale)", fontsize=11)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rosenbrock_loss_curve.png", dpi=150, bbox_inches='tight')
plt.close()

print("Benchmark plots saved successfully with identical learning rate and starting conditions.")
