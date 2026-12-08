import matplotlib.pyplot as plt
import numpy as np

def RK4(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt / 2 * k1)
    k3 = f(t + dt / 2, y + dt / 2 * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

N_osc = 100 # liczba oscylatorów
dt_2 = 0.005 # krok czasowy
Nt_2 = 10000 
K_funkc = 0.5 #slabe sprzezenie oscylatory na siebie nie wplywaja
K_sync = 5.0 #silne sprzezenie oscylatory sie sychronizuja

np.random.seed(42)
omega = np.random.normal(loc=40.0, scale=2.0, size=N_osc)
theta_init = np.random.uniform(0, 2 * np.pi, size=N_osc)

# Funkcja licząca parametr porządku
def policz_r(theta):
    sr_x = np.mean(np.cos(theta))  
    sr_y = np.mean(np.sin(theta)) 
    dlugosc_r = np.sqrt(sr_x**2 + sr_y**2)  # twierdzenie Pitagorasa
    kat_psi = np.arctan2(sr_y, sr_x)        # średni kąt (potrzebny do strzałki)
    return dlugosc_r, kat_psi

def simulate_kuramoto(K):
    # Prawa strona równania 
    def f_kuramoto(t, theta):
        dtheta = np.zeros(N_osc)
        for i in range(N_osc):
            # wpływ wszystkich oscylatorów na i-ty oscylator
            suma_sinusow = np.sum(np.sin(theta - theta[i]))
            dtheta[i] = omega[i] + (K / N_osc) * suma_sinusow
        return dtheta
    
    theta = np.copy(theta_init)
    t_arr = np.zeros(Nt_2)
    r_arr = np.zeros(Nt_2)
    theta_history = np.zeros((Nt_2, N_osc))
    
    t = 0.0
    for step in range(Nt_2):
        theta_history[step] = theta
        r_arr[step], _ = policz_r(theta)
        t_arr[step] = t
        
        theta = RK4(f_kuramoto, t, theta, dt_2)
        t += dt_2
        
    return t_arr, r_arr, theta_history

t2_arr, r_funkc, theta_hist_funkc = simulate_kuramoto(K_funkc)
_, r_sync, theta_hist_sync = simulate_kuramoto(K_sync)

# --- WYKRES 1: Parametr porządku r(t) ---
plt.figure(figsize=(8, 5))
plt.plot(t2_arr, r_funkc, label=f"Stan funkcjonalny (K = {K_funkc})")
plt.plot(t2_arr, r_sync, label=f"Stan patologiczny (K = {K_sync})")
plt.title("Czasowa ewolucja parametru porządku |r(t)|")
plt.xlabel("Czas (t)")
plt.ylabel("Parametr porządku |r(t)|")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True)
plt.tight_layout()

# --- WYKRES 2: Wykresy biegunowe na koniec symulacji ---
fig_polar, (ax_p1, ax_p2) = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(11, 5))

theta_end_funkc = np.mod(theta_hist_funkc[-1], 2 * np.pi)
theta_end_sync = np.mod(theta_hist_sync[-1], 2 * np.pi)

r_end_funkc, kat_end_funkc = policz_r(theta_end_funkc)
r_end_sync, kat_end_sync = policz_r(theta_end_sync)

ax_p1.scatter(theta_end_funkc, np.ones(N_osc), alpha=0.75, color="tab:blue")
ax_p1.annotate("", xy=(kat_end_funkc, r_end_funkc), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax_p1.set_title(f"K = {K_funkc} (|r| = {r_end_funkc:.2f})", pad=15)
ax_p1.set_rticks([])

ax_p2.scatter(theta_end_sync, np.ones(N_osc), alpha=0.75, color="tab:orange")
ax_p2.annotate("", xy=(kat_end_sync, r_end_sync), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax_p2.set_title(f"K = {K_sync} (|r| = {r_end_sync:.2f})", pad=15)
ax_p2.set_rticks([])

plt.tight_layout()

# --- WYKRES 3: Mapy cieplne faz ---
fig_theta, (ax_t1, ax_t2) = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True, layout="constrained"
)

im_t1 = ax_t1.imshow(
    theta_hist_funkc.T % (2 * np.pi),
    aspect="auto",
    origin="lower",
    extent=[0, Nt_2 * dt_2, 0, N_osc],
    cmap="hsv",
    interpolation="nearest",
    vmin=0,
    vmax=2 * np.pi
)
ax_t1.set_title(f"A) Brak Synchronizacji (K = {K_funkc})")
ax_t1.set_xlabel("Czas (t)")
ax_t1.set_ylabel("Indeks oscylatora (i)")

im_t2 = ax_t2.imshow(
    theta_hist_sync.T % (2 * np.pi),
    aspect="auto",
    origin="lower",
    extent=[0, Nt_2 * dt_2, 0, N_osc],
    cmap="hsv",
    interpolation="nearest",
    vmin=0,
    vmax=2 * np.pi
)
ax_t2.set_title(f"B) Pełna Synchronizacja (K = {K_sync})")
ax_t2.set_xlabel("Czas (t)")

fig_theta.colorbar(im_t2, ax=[ax_t1, ax_t2], label="Faza theta_i(t) [radiany]")


plt.show()