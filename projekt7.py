import matplotlib.pyplot as plt
import numpy as np

N = 128
DX = 0.2
EPS = 1e-8
STEPS = (16, 8, 4, 2, 1)
XMAX = N * DX
YMAX = N * DX
SIGMA = 0.1 * XMAX


def density():
    x = DX * np.arange(N + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    positive = np.exp(-((X - 0.35 * XMAX) ** 2 + (Y - 0.5 * YMAX) ** 2) / SIGMA**2)
    negative = np.exp(-((X - 0.65 * XMAX) ** 2 + (Y - 0.5 * YMAX) ** 2) / SIGMA**2)
    return positive - negative


def averaged_density(rho, k):
    half = k // 2
    c = np.ones(2 * half + 1)
    if half > 0:
        c[0] = c[-1] = 0.5
    weights = np.outer(c, c)
    result = np.zeros_like(rho)
    for i in range(k, N, k):
        for j in range(k, N, k):
            cell = rho[i - half : i + half + 1, j - half : j + half + 1]
            result[i, j] = np.sum(weights * cell) / weights.sum()
    return result


def relax(V, rho, k):
    h2 = (k * DX) ** 2
    for i in range(k, N, k):
        for j in range(k, N, k):
            V[i, j] = 0.25 * (
                V[i + k, j] + V[i - k, j] + V[i, j + k] + V[i, j - k] + h2 * rho[i, j]
            )


def functional(V, rho, k):
    h = k * DX
    S = 0.0
    for i in range(0, N, k):
        for j in range(0, N, k):
            dvdx = (V[i + k, j] - V[i, j] + V[i + k, j + k] - V[i, j + k]) / (2 * h)
            dvdy = (V[i, j + k] - V[i, j] + V[i + k, j + k] - V[i + k, j]) / (2 * h)
            S += h**2 * (0.5 * (dvdx**2 + dvdy**2) - rho[i, j] * V[i, j])
    return S


def refine(V, k):
    m = k // 2
    for i in range(0, N, k):
        for j in range(0, N, k):
            a = V[i, j]
            b = V[i + k, j]
            c = V[i, j + k]
            d = V[i + k, j + k]
            V[i + m, j + m] = 0.25 * (a + b + c + d)
            V[i + k, j + m] = 0.5 * (b + d)
            V[i + m, j + k] = 0.5 * (c + d)
            V[i + m, j] = 0.5 * (a + b)
            V[i, j + m] = 0.5 * (a + c)
    V[0, :] = V[N, :] = 0.0
    V[:, 0] = V[:, N] = 0.0


def solve():
    rho = density()
    V = np.zeros((N + 1, N + 1))
    results = {}
    for k in STEPS:
        rho_k = averaged_density(rho, k)
        relax(V, rho_k, k)
        history = [functional(V, rho_k, k)]
        while True:
            relax(V, rho_k, k)
            history.append(functional(V, rho_k, k))
            if abs((history[-1] - history[-2]) / history[-2]) < EPS:
                break
        results[k] = (V[::k, ::k].copy(), np.array(history))
        if k > 1:
            refine(V, k)
    return results


def zadanie1(results):
    for k, (_, history) in results.items():
        iterations = np.arange(1, len(history) + 1)
        plt.figure(figsize=(7, 5))
        plt.plot(iterations, history)
        plt.xlabel("numer iteracji")
        plt.ylabel(r"$S^{(k)}$")
        plt.title(f"Całka funkcjonalna, k = {k}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"S_k{k}.png", dpi=150)
        print(f"k = {k:2d}: iteracje = {len(history):5d}, S = {history[-1]:.8f}")


def zadanie2(results):
    for k, (V, _) in results.items():
        x = np.linspace(0, XMAX, V.shape[0])
        y = np.linspace(0, YMAX, V.shape[1])
        limit = np.abs(V).max()
        plt.figure(figsize=(7, 6))
        plt.pcolormesh(x, y, V.T, cmap="RdBu_r", shading="nearest", vmin=-limit, vmax=limit)
        plt.colorbar(label="V")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Potencjał V, k = {k}")
        plt.gca().set_aspect("equal")
        plt.tight_layout()
        plt.savefig(f"V_k{k}.png", dpi=150)


if __name__ == "__main__":
    results = solve()
    zadanie1(results)
    zadanie2(results)
    plt.show()
