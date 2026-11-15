from benchmark_function import loss, gradient, START_POINT, DEFAULT_LR, DEFAULT_EPOCHS

# Shared parameters (pure Python list)
theta = list(START_POINT)
lr = DEFAULT_LR

print(f"SGD (Pure Python) | Initial Point: {theta}, LR: {lr}")
for t in range(1, DEFAULT_EPOCHS + 1):
    gx, gy = gradient(theta[0], theta[1])
    
    # Standard SGD update: θ = θ - α * g
    theta[0] -= lr * gx
    theta[1] -= lr * gy
    
    print(f"Step {t:>2}: x={theta[0]:.4f}, y={theta[1]:.4f}, loss={loss(theta[0], theta[1]):.4f}")
