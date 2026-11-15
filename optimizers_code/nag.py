from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python)
theta = list(START_POINT)
lr = DEFAULT_LR
beta = 0.9
vx, vy = 0.0, 0.0  # Velocity vector

print(f"NAG (Pure Python) | Initial Point: {theta}, LR: {lr}, Beta: {beta}")
for t in range(1, DEFAULT_EPOCHS + 1):
    # Step 1: Lookahead position (θ - β * v)
    x_ahead = theta[0] - beta * vx
    y_ahead = theta[1] - beta * vy
    
    # Step 2: Evaluate gradient at future lookahead position
    gx, gy = gradient(x_ahead, y_ahead)
    
    # Step 3: Update velocity and position
    vx = beta * vx + lr * gx
    vy = beta * vy + lr * gy
    theta[0] -= vx
    theta[1] -= vy
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
