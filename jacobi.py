import numpy as np

def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

def g1A(x, y):
    return (-y + np.sqrt(y**2 + 40)) / 2

def g2A(x, y):
    return (-1 + np.sqrt(1 + 684*x)) / (6*x)

def fixed_point_jacobi(x0, y0, eps=1e-6, max_iter=100):
    print("\n1. Iterasi Titik Tetap (Jacobi)")
    for k in range(1, max_iter + 1):
        x_new = g1A(x0, y0)
        y_new = g2A(x0, y0)
        err = np.sqrt(f1(x_new, y_new)**2 + f2(x_new, y_new)**2)
        print(f"Iter {k:2d}: x={x_new:.6f}, y={y_new:.6f}, ||F||={err:.6e}")
        if err < eps:
            break
        x0, y0 = x_new, y_new
    return x_new, y_new, k

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6
    max_iter = 100

    xj, yj, kj = fixed_point_jacobi(x0, y0, eps, max_iter)
    print(f"\nHasil Akhir Jacobi: x={xj:.6f}, y={yj:.6f}, iterasi={kj}")
