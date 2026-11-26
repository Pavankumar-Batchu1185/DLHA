import math
from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python)
theta = list(START_POINT)
lr = DEFAULT_LR
beta1 = 0.9
beta2 = 0.999
eps = 1e-8

mx, my = 0.0, 0.0  # 1st moment (mean of gradients / direction)
vx, vy = 0.0, 0.0  # 2nd raw moment (mean of squared gradients / uncentered variance)

print(f"Adam (Pure Python) | Initial Point: {theta}, LR: {lr}, Beta1: {beta1}, Beta2: {beta2}")
for t in range(1, DEFAULT_EPOCHS + 1):
    gx, gy = gradient(theta[0], theta[1])
    
    # 1st moment update
    mx = beta1 * mx + (1.0 - beta1) * gx
    my = beta1 * my + (1.0 - beta1) * gy
    
    # 2nd moment update
    vx = beta2 * vx + (1.0 - beta2) * (gx**2)
    vy = beta2 * vy + (1.0 - beta2) * (gy**2)
    
    # Bias correction
    m_hat_x = mx / (1.0 - beta1**t)
    m_hat_y = my / (1.0 - beta1**t)
    v_hat_x = vx / (1.0 - beta2**t)
    v_hat_y = vy / (1.0 - beta2**t)
    
    # Adaptive update per dimension
    theta[0] -= lr * m_hat_x / (math.sqrt(v_hat_x) + eps)
    theta[1] -= lr * m_hat_y / (math.sqrt(v_hat_y) + eps)
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
