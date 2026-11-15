from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python)
theta = list(START_POINT)
lr = DEFAULT_LR
beta = 0.9
vx, vy = 0.0, 0.0  # Velocity vector

print(f"Momentum (Pure Python) | Initial Point: {theta}, LR: {lr}, Beta: {beta}")
for t in range(1, DEFAULT_EPOCHS + 1):
    gx, gy = gradient(theta[0], theta[1])
    
    # Accumulate velocity: v = β * v + g
    vx = beta * vx + gx
    vy = beta * vy + gy
    
    # Update position: θ = θ - α * v
    theta[0] -= lr * vx
    theta[1] -= lr * vy
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
