import numpy as np

def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

def newton_raphson(x0, y0, eps=1e-6, max_iter=100):
    print("\n3. Newton-Raphson")
    for k in range(1, max_iter + 1):
        F = np.array([f1(x0, y0), f2(x0, y0)])
        J = np.array([
            [2*x0 + y0, x0],
            [3*y0**2, 1 + 6*x0*y0]
        ])
        delta = np.linalg.solve(J, -F)
        x_new, y_new = x0 + delta[0], y0 + delta[1]
        err = np.linalg.norm(F, 2)
        print(f"Iter {k:2d}: x={x_new:.6f}, y={y_new:.6f}, ||F||={err:.6e}")
        if err < eps:
            break
        x0, y0 = x_new, y_new
    return x_new, y_new, k

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    xn, yn, kn = newton_raphson(x0, y0, eps, max_iter)
    print(f"\nHasil Akhir Newton-Raphson: x={xn:.6f}, y={yn:.6f}, iterasi={kn}")
