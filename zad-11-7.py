import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

omega = 1
tstart = 0
tend = 20
delta_t = [0.05, 0.01, 0.001]

def rhs(t, y):
    return [y[1], -5*y[0]*y[1] - (y[0]+7)*np.sin(omega*t)]

ref = solve_ivp(rhs, [tstart, tend], [6, 1.5],
                rtol=1e-10, atol=1e-12, dense_output=True)

fig1, ax = plt.subplots(1, 2, figsize=(12, 6))
t_ref = np.linspace(tstart, tend, 1000)
ax[0].plot(t_ref, ref.sol(t_ref)[0], label='referencyjne', color='black')

for dt in delta_t:
    t_euler = np.arange(tstart, tend + dt/2, dt)
    x_euler = np.zeros(len(t_euler))
    x_euler[0] = 6
    v_n = 1.5

    for i in range(len(x_euler)-1):
        t_n = t_euler[i]
        x_n = x_euler[i]
        x_euler[i+1] = x_n + dt*v_n
        v_n = v_n + dt*(-5*x_n*v_n - (x_n+7)*np.sin(omega*t_n))

    ax[0].plot(t_euler, x_euler, '--', label=f'Euler dt={dt}')
    ax[1].semilogy(t_euler, abs(x_euler - ref.sol(t_euler)[0]), label=f'błąd dt={dt}')

ax[0].set_title('rozwiązanie x(t)')
ax[1].set_title('błąd względem referencyjnego')
for a in ax:
    a.set_xlabel('t')
    a.grid(True)
    a.legend()
plt.show()