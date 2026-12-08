import numpy as np
import matplotlib.pyplot as plt

# 1. Parametry z instrukcji
dx = 0.1
Nx = 50
Ny = 100
Rc = 1.0
Vc = 10.0
eps = 1e-8

x = np.arange(Nx + 1) * dx
y = np.arange(Ny + 1) * dx
x_mid = dx * Nx / 2.0
y_mid = dx * Ny / 2.0

# 2. Inicjalizacja siatki i warunków Dirichleta
Vs = np.zeros((Nx + 1, Ny + 1))
maska_nanorurki = np.zeros((Nx + 1, Ny + 1), dtype=bool)

for i in range(Nx + 1):
    for j in range(Ny + 1):
        if (x[i] - x_mid)**2 + (y[j] - y_mid)**2 <= Rc**2:
            Vs[i, j] = Vc
            maska_nanorurki[i, j] = True

Vn = np.copy(Vs)

# Funkcja obliczająca całkę funkcjonalną S
def policz_S(V):
    dV_dx = (V[1:, :-1] - V[:-1, :-1]) / dx
    dV_dy = (V[:-1, 1:] - V[:-1, :-1]) / dx
    return 0.5 * (dx**2) * np.sum(dV_dx**2 + dV_dy**2)

# 3. Główna pętla relaksacji globalnej
historia_S = []
S_poprzednie = policz_S(Vs)
historia_S.append(S_poprzednie)

it = 0
while True:
    it += 1
    # Krok 1: Nowa tablica Vn ze starej Vs
    for i in range(1, Nx):
        for j in range(1, Ny):
            if not maska_nanorurki[i, j]:
                Vn[i, j] = 0.25 * (Vs[i+1, j] + Vs[i-1, j] + Vs[i, j+1] + Vs[i, j-1])
    
    
    Vn[0, 1:Ny] = Vn[1, 1:Ny]
    Vn[Nx, 1:Ny] = Vn[Nx-1, 1:Ny]
    
    #Przepisanie nowej tablicy do starej
    Vs = np.copy(Vn)
    
    # Sprawdzenie warunku stopu
    S_aktualne = policz_S(Vs)
    historia_S.append(S_aktualne)
    if abs((S_aktualne - S_poprzednie) / S_poprzednie) < eps:
        break
    S_poprzednie = S_aktualne

print(f"Relaksacja globalna zakończona po {it} iteracjach (S = {S_aktualne:.6f}).")

# 4. Obliczenie pola elektrycznego E = -grad(V) 
Ex = np.zeros_like(Vs)
Ey = np.zeros_like(Vs)
Ex[1:-1, 1:-1] = -(Vs[2:, 1:-1] - Vs[:-2, 1:-1]) / (2 * dx)
Ey[1:-1, 1:-1] = -(Vs[1:-1, 2:] - Vs[1:-1, :-2]) / (2 * dx)
Ey[0, 1:-1] = -(Vs[0, 2:] - Vs[0, :-2]) / (2 * dx)
Ey[-1, 1:-1] = -(Vs[-1, 2:] - Vs[-1, :-2]) / (2 * dx)

# 5. Rysowanie wykresów 
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

# Zadanie 1
ax1.plot(historia_S)
ax1.set_title("Zad. 1: Zbieżność S (relaksacja globalna)")
ax1.set_xlabel("Iteracja")
ax1.set_ylabel("Całka S")
ax1.set_yscale("log")
ax1.grid(True)

# Zadanie 2
im = ax2.imshow(Vs.T, origin="lower", extent=[0, Nx*dx, 0, Ny*dx], aspect="equal", cmap="inferno")
ax2.set_title("Zad. 2: Potencjał V (globalna)")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
fig.colorbar(im, ax=ax2, label="V [V]")

# Zadanie 3
X, Y = np.meshgrid(x, y, indexing="ij")
krok = 3
ax3.quiver(X[::krok, ::krok], Y[::krok, ::krok], Ex[::krok, ::krok], Ey[::krok, ::krok], scale=60)
ax3.set_title("Zad. 3: Pole elektryczne E")
ax3.set_xlabel("x")
ax3.set_ylabel("y")
ax3.set_aspect("equal")

plt.tight_layout()
plt.show()