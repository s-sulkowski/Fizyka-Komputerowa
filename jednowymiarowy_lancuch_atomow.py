import matplotlib.pyplot as plt
import numpy as np

N = 50 # ilość atomów
dt = 0.02    # krok czasowy    
delta = 0.1  # długość spoczynkowa sprężyny  
alpha = 1.0  # prawo Hooke'a (stała sprężystości)    
m = 1.0         # masa atomów
Nt = 5000        # liczba kroków czasowych

x0 = np.arange(N + 1) * delta
x_max = x0[-1]
x_L = x_max / 4.0
x_R = 3.0 * x_max / 4.0
sigma = 3.0 * delta  # szerokość paczki gaussowskiej

# Warunki początkowe 
x = np.copy(x0)
#Zaburzenia Atomow w postaci dwóch paczek gaussowskich
x[1:-1] += (delta / 3.0) * np.exp(-((x0[1:-1] - x_L) ** 2) / (2 * sigma ** 2)) \
         - (delta / 3.0) * np.exp(-((x0[1:-1] - x_R) ** 2) / (2 * sigma ** 2))
v = np.zeros(N + 1)

# Wektor stanu y przechowuje jednocześnie położenia i prędkości: 
y = np.concatenate([x, v])

# Prawa strona układu równań 
def f(t, y):
    curr_x = y[:N + 1]
    curr_v = y[N + 1:]
    
    dxdt = np.zeros(N + 1)
    dvdt = np.zeros(N + 1)
    
    # Dla atomów wewnętrznych i = 1, ..., N-1
    dxdt[1:-1] = curr_v[1:-1]
    dvdt[1:-1] = (alpha / m) * (curr_x[:-2] - 2.0 * curr_x[1:-1] + curr_x[2:])
    
    # Skrajne atomy (i=0 oraz i=N) mają pochodne równe 0 
    return np.concatenate([dxdt, dvdt])

def RK4(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt / 2 * k1)
    k3 = f(t + dt / 2, y + dt / 2 * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

t_arr = np.zeros(Nt)
T_arr = np.zeros(Nt)          # energia kinetyczna
U_arr = np.zeros(Nt)          # energia potencjalna
E_arr = np.zeros(Nt)          # energia całkowita
dx_history = np.zeros((Nt, N + 1))  # historia wychyleń z położenia równowagi


t = 0.0
for step in range(Nt):
    curr_x = y[:N + 1]
    curr_v = y[N + 1:]
    
    
    T_arr[step] = 0.5 * m * np.sum(curr_v ** 2)
    U_arr[step] = 0.5 * alpha * np.sum((curr_x[:-1] - curr_x[1:] + delta) ** 2)
    E_arr[step] = T_arr[step] + U_arr[step]
    
    # Wychylenie z położenia równowagi
    dx_history[step] = curr_x - x0
    t_arr[step] = t
    
    # Krok czasowy RK4
    y = RK4(f, t, y, dt)
    t += dt

# Zapis wychyleń wszystkich cząstek w każdej chwili czasowej do pliku
np.savetxt("wychylenia_atomow.txt", dx_history, header="Wychylenia delta_x_i(t) w kolejnych krokach czasowych")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 1. Wykres energii w funkcji czasu
ax1.plot(t_arr, T_arr, label="Energia kinetyczna (T)")
ax1.plot(t_arr, U_arr, label="Energia potencjalna (U)")
ax1.plot(t_arr, E_arr, "--", color="black", label="Energia całkowita (E)")
ax1.set_title("Ewolucja energii układu w czasie")
ax1.set_xlabel("Czas t")
ax1.set_ylabel("Energia")
ax1.legend()
ax1.grid(True)

im = ax2.imshow(
    dx_history,
    aspect="auto",
    origin="lower",
    extent=[0, N, 0, Nt * dt], #przesklaowanie numeru kroku na czas
    cmap="RdBu_r"
)
ax2.set_title("Propagacja zaburzenia $\\delta x_i(t)$")
ax2.set_xlabel("Indeks atomu i")
ax2.set_ylabel("Czas t")
fig.colorbar(im, ax=ax2, label="Wychylenie $\\delta x_i$")

plt.tight_layout()
plt.show()