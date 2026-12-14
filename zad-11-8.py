import matplotlib.pyplot as plt
import numpy as np
# Problem 11.8, równanie logistyczne
# Równanie:     dx/dt = x * (1 - x),   x(0) = 0.1
#
# Wyprowadzenie:
#   dx / (x*(1-x)) = dt
#   (1/x + 1/(1-x)) dx = dt
#   ln(x/(1-x)) - ln(0.1/0.9) = t
#   x/(1-x) = exp(t) / 9
#
# Rozwiązanie:  x(t) = 1 / (1 + 9*exp(-t))
y0 = 0.1
tstart = 0
tend = 10
delta_t = [0.01, 0.1, 1.0]

fig1, ax = plt.subplots(1, 2, figsize=(12, 6))
t_anlityczne = np.linspace(tstart, tend, 500)

def y_dok(t):
    return 1/(1 + 9*np.exp(-t))

ax[0].plot(t_anlityczne, y_dok(t_anlityczne), label='analityczne', color='black')

for dt in delta_t:
    t_rk4 = np.arange(tstart, tend + dt/2, dt)
    y_rk4 = np.zeros(len(t_rk4))
    y_rk4[0] = y0

    for i in range(len(y_rk4)-1):
        y_n = y_rk4[i]
        k1 = y_n*(1 - y_n)
        k2 = (y_n+dt/2*k1)*(1 - (y_n+dt/2*k1))
        k3 = (y_n+dt/2*k2)*(1 - (y_n+dt/2*k2))
        k4 = (y_n+dt*k3)*(1 - (y_n+dt*k3))
        y_rk4[i+1] = y_n + dt/6*(k1+2*k2+2*k3+k4)

    ax[0].plot(t_rk4, y_rk4, '--', label=f'RK4 dt={dt}')
    ax[1].semilogy(t_rk4, abs(y_rk4-y_dok(t_rk4)), label=f'błąd dt={dt}')

ax[0].set_title('rozwiązanie')
ax[1].set_title('błąd')
for a in ax:
    a.set_xlabel('t')
    a.grid(True)
    a.legend()
plt.show()