import matplotlib.pyplot as plt
import numpy as np

def RK4(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt / 2 * k1)
    k3 = f(t + dt / 2, y + dt / 2 * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

N_osc = 100
dt_2 = 0.005
Nt_2 = 10000
K_funkc = 0.5
K_sync = 5.0

np.random.seed(42)
omega = np.random.normal(loc=40.0, scale=2.0, size=N_osc)
theta_init = np.random.uniform(0, 2 * np.pi, size=N_osc)

def simulate_kuramoto(K):
    def f_kuramoto(t, theta):
        diff = theta[None, :] - theta[:, None]
        return omega + (K / N_osc) * np.sum(np.sin(diff), axis=1)
    
    theta = np.copy(theta_init)
    t_arr = np.zeros(Nt_2)
    r_arr = np.zeros(Nt_2)
    theta_history = np.zeros((Nt_2, N_osc))
    
    t = 0.0
    for step in range(Nt_2):
        theta_history[step] = theta
        r_arr[step] = np.abs(np.mean(np.exp(1j * theta)))
        t_arr[step] = t
        
        theta = RK4(f_kuramoto, t, theta, dt_2)
        t += dt_2
        
    return t_arr, r_arr, theta_history

t2_arr, r_funkc, theta_hist_funkc = simulate_kuramoto(K_funkc)
_, r_sync, theta_hist_sync = simulate_kuramoto(K_sync)

# --- WYKRES 3: r ---
plt.figure(figsize=(8, 5))
plt.plot(t2_arr, r_funkc, label=f"Stan funkcjonalny ($K_{{funkc}} = {K_funkc}$)")
plt.plot(t2_arr, r_sync, label=f"Stan patologiczny ($K_{{sync}} = {K_sync}$)")
plt.title("Czasowa ewolucja parametru porządku $|r(t)|$")
plt.xlabel("Czas (t)")
plt.ylabel("Parametr porządku $|r(t)|$")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True)
plt.tight_layout()

fig_polar, (ax_p1, ax_p2) = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(11, 5))

theta_end_funkc = np.mod(theta_hist_funkc[-1], 2 * np.pi)
theta_end_sync = np.mod(theta_hist_sync[-1], 2 * np.pi)

ax_p1.scatter(theta_end_funkc, np.ones(N_osc), alpha=0.75, color="tab:blue")
mean_vec_funkc = np.mean(np.exp(1j * theta_end_funkc))
ax_p1.annotate("", xy=(np.angle(mean_vec_funkc), np.abs(mean_vec_funkc)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax_p1.set_title(f"$K_{{funkc}} = {K_funkc}$ ($|r|={np.abs(mean_vec_funkc):.2f}$)", pad=15)
ax_p1.set_rticks([])

ax_p2.scatter(theta_end_sync, np.ones(N_osc), alpha=0.75, color="tab:orange")
mean_vec_sync = np.mean(np.exp(1j * theta_end_sync))
ax_p2.annotate("", xy=(np.angle(mean_vec_sync), np.abs(mean_vec_sync)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax_p2.set_title(f"$K_{{sync}} = {K_sync}$ ($|r|={np.abs(mean_vec_sync):.2f}$)", pad=15)
ax_p2.set_rticks([])

plt.tight_layout()


fig_theta, (ax_t1, ax_t2) = plt.subplots(1, 2, figsize=(12, 5))

im_t1 = ax_t1.imshow(
    np.abs(theta_hist_funkc).T,
    aspect="auto",
    origin="lower",
    extent=[0, Nt_2 * dt_2, 0, N_osc]
)
ax_t1.set_title(f"$|\\theta_i(t)|$ dla $K_{{funkc}} = {K_funkc}$")
ax_t1.set_xlabel("Czas (t)")
ax_t1.set_ylabel("Indeks oscylatora (i)")
fig_theta.colorbar(im_t1, ax=ax_t1, label="$|\\theta_i|$ [rad]")

im_t2 = ax_t2.imshow(
    np.abs(theta_hist_sync).T,
    aspect="auto",
    origin="lower",
    extent=[0, Nt_2 * dt_2, 0, N_osc]
)
ax_t2.set_title(f"$|\\theta_i(t)|$ dla $K_{{sync}} = {K_sync}$")
ax_t2.set_xlabel("Czas (t)")
ax_t2.set_ylabel("Indeks oscylatora (i)")
fig_theta.colorbar(im_t2, ax=ax_t2, label="$|\\theta_i|$ [rad]")

plt.tight_layout()
plt.show()