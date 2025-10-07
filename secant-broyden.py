import numpy as np

def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

def broyden_secant(x0, y0, eps=1e-6, max_iter=100):
    print("\n4. Secant (Broyden)")
    # Tebakan awal kedua sedikit digeser
    x1, y1 = x0 + 1e-3, y0 + 1e-3
    F0 = np.array([f1(x0, y0), f2(x0, y0)])
    F1 = np.array([f1(x1, y1), f2(x1, y1)])
    B = np.eye(2)
    s = np.array([x1 - x0, y1 - y0])
    yv = F1 - F0
    B = B + np.outer(yv - B @ s, s) / (s @ s)
    x, y = x1, y1
    for k in range(1, max_iter + 1):
        F = np.array([f1(x, y), f2(x, y)])
        delta = np.linalg.solve(B, -F)
        x_new, y_new = x + delta[0], y + delta[1]
        err = np.linalg.norm(F, 2)
        print(f"Iter {k:2d}: x={x_new:.6f}, y={y_new:.6f}, ||F||={err:.6e}")
        if err < eps:
            break
        s = np.array([x_new - x, y_new - y])
        yv = np.array([f1(x_new, y_new), f2(x_new, y_new)]) - F
        B = B + np.outer(yv - B @ s, s) / (s @ s)
        x, y = x_new, y_new
    return x_new, y_new, k

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    xb, yb, kb = broyden_secant(x0, y0, eps, max_iter)
    print(f"\nHasil Akhir Secant (Broyden): x={xb:.6f}, y={yb:.6f}, iterasi={kb}")
