import math
from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python)
theta = list(START_POINT)
lr = DEFAULT_LR
beta = 0.9
eps = 1e-8
sx, sy = 0.0, 0.0  # Exponential moving average of squared gradients

print(f"RMSProp (Pure Python) | Initial Point: {theta}, LR: {lr}, Beta: {beta}")
for t in range(1, DEFAULT_EPOCHS + 1):
    gx, gy = gradient(theta[0], theta[1])
    
    # Exponential moving average of squared gradients
    sx = beta * sx + (1.0 - beta) * (gx**2)
    sy = beta * sy + (1.0 - beta) * (gy**2)
    
    # Adaptive update per dimension
    theta[0] -= (lr / (math.sqrt(sx) + eps)) * gx
    theta[1] -= (lr / (math.sqrt(sy) + eps)) * gy
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
