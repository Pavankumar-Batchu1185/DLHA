import math

# ─────────────────────────────────────────────────────────────
# Benchmark Objective Function: Rosenbrock Function (Pure Python)
# f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
# Global minimum: (1.0, 1.0) where f(1, 1) = 0.0
# ─────────────────────────────────────────────────────────────

def loss(x, y):
    """Computes objective value f(x, y)."""
    return (1.0 - x)**2 + 100.0 * (y - x**2)**2

def gradient(x, y):
    """Computes exact analytical gradients [df/dx, df/dy] using only standard Python floats."""
    dx = -2.0 * (1.0 - x) - 400.0 * x * (y - x**2)
    dy =  200.0 * (y - x**2)
    return [dx, dy]

# Shared initial state and hyperparameters across all optimizers
START_POINT = [-1.0, 1.0]
DEFAULT_LR = 0.001
DEFAULT_EPOCHS = 20
