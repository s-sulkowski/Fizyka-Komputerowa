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

def policz_S(V):
    dV_dx = (V[1:, :-1] - V[:-1, :-1]) / dx
    dV_dy = (V[:-1, 1:] - V[:-1, :-1]) / dx
    return 0.5 * (dx**2) * np.sum(dV_dx**2 + dV_dy**2)

# 2. Funkcja relaksacji lokalnej dla zadanego omega
def relaksacja_lokalna(omega):
    # Tworzymy jedną tablicę V i maskę nanorurki
    V = np.zeros((Nx + 1, Ny + 1))
    maska_nanorurki = np.zeros((Nx + 1, Ny + 1), dtype=bool)
    
    for i in range(Nx + 1):
        for j in range(Ny + 1):
            if (x[i] - x_mid)**2 + (y[j] - y_mid)**2 <= Rc**2:
                V[i, j] = Vc
                maska_nanorurki[i, j] = True

    historia_S = []
    S_poprzednie = policz_S(V)
    historia_S.append(S_poprzednie)

    it = 0
    while True:
        it += 1
        # Krok 1: Aktualizacja W MIEJSCU na jednej tablicy V
        for i in range(1, Nx):
            for j in range(1, Ny):
                if not maska_nanorurki[i, j]:
                    V[i, j] = (1.0 - omega) * V[i, j] + (omega / 4.0) * (
                        V[i+1, j] + V[i-1, j] + V[i, j+1] + V[i, j-1]
                    )
        
        # Krok 2: Warunki brzegowe Neumanna
        V[0, 1:Ny] = V[1, 1:Ny]
        V[Nx, 1:Ny] = V[Nx-1, 1:Ny]
        
        # Sprawdzenie warunku stopu
        S_aktualne = policz_S(V)
        historia_S.append(S_aktualne)
        if abs((S_aktualne - S_poprzednie) / S_poprzednie) < eps:
            break
        S_poprzednie = S_aktualne

    print(f"Relaksacja lokalna (omega = {omega}) zakończona po {it} iteracjach (S = {S_aktualne:.6f}).")
    return V, historia_S

# 3. Uruchomienie dla wszystkich omega z Zadania 4
wartosci_omega = [1.0, 1.4, 1.8, 1.9]
wyniki_S = {}
V_19 = None

for w in wartosci_omega:
    V_wynik, S_wynik = relaksacja_lokalna(w)
    wyniki_S[w] = S_wynik
    if w == 1.9:
        V_19 = V_wynik

# 4. Pole elektryczne dla omega = 1.9 (Zadanie 5)
Ex = np.zeros_like(V_19)
Ey = np.zeros_like(V_19)
Ex[1:-1, 1:-1] = -(V_19[2:, 1:-1] - V_19[:-2, 1:-1]) / (2 * dx)
Ey[1:-1, 1:-1] = -(V_19[1:-1, 2:] - V_19[1:-1, :-2]) / (2 * dx)
Ey[0, 1:-1] = -(V_19[0, 2:] - V_19[0, :-2]) / (2 * dx)
Ey[-1, 1:-1] = -(V_19[-1, 2:] - V_19[-1, :-2]) / (2 * dx)

# 5. Rysowanie wykresów (Zadania 4 i 5)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

# Zadanie 4: Wszystkie omega na jednym wykresie
for w in wartosci_omega:
    ax1.plot(wyniki_S[w], label=f"$\\omega = {w}$ ({len(wyniki_S[w])-1} it.)")
ax1.set_title("Zad. 4: Zbieżność S dla różnych $\\omega$")
ax1.set_xlabel("Iteracja")
ax1.set_ylabel("Całka S")
ax1.set_yscale("log")
ax1.legend()
ax1.grid(True)

# Zadanie 5a: Mapa potencjału dla omega = 1.9
im = ax2.imshow(V_19.T, origin="lower", extent=[0, Nx*dx, 0, Ny*dx], aspect="equal", cmap="inferno")
ax2.set_title("Zad. 5: Potencjał V ($\\omega = 1.9$)")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
fig.colorbar(im, ax=ax2, label="V [V]")

# Zadanie 5b: Pole elektryczne dla omega = 1.9
X, Y = np.meshgrid(x, y, indexing="ij")
krok = 3
ax3.quiver(X[::krok, ::krok], Y[::krok, ::krok], Ex[::krok, ::krok], Ey[::krok, ::krok], scale=60)
ax3.set_title("Zad. 5: Pole E ($\\omega = 1.9$)")
ax3.set_xlabel("x")
ax3.set_ylabel("y")
ax3.set_aspect("equal")

plt.tight_layout()
plt.show()