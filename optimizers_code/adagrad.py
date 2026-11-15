import math
from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python)
theta = list(START_POINT)
lr = DEFAULT_LR
eps = 1e-8
Gx, Gy = 0.0, 0.0  # Sum of squared gradients

print(f"AdaGrad (Pure Python) | Initial Point: {theta}, LR: {lr}, Eps: {eps}")
for t in range(1, DEFAULT_EPOCHS + 1):
    gx, gy = gradient(theta[0], theta[1])
    
    # Accumulate squared gradients
    Gx += gx**2
    Gy += gy**2
    
    # Adaptive update per dimension
    theta[0] -= (lr / (math.sqrt(Gx) + eps)) * gx
    theta[1] -= (lr / (math.sqrt(Gy) + eps)) * gy
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
