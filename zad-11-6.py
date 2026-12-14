import matplotlib.pyplot as plt
import numpy as np
# Problem 11.6, równanie (11.27)
# Równanie:     dx/dt = alpha * exp(-lam*t) * x,   x(0) = 1,  alpha = 1,  lam = 1
#
# Wyprowadzenie:
#   dx/x = alpha * exp(-lam*t) dt
#   całka od x(0) do x(t) z dx/x = całka od 0 do t z alpha*exp(-lam*s) ds
#   ln(x(t)/x(0)) = alpha/lam * (1 - exp(-lam*t))
#
# Rozwiązanie:  x(t) = x(0) * exp( alpha/lam * (1 - exp(-lam*t)) )
# Uwaga: w treści zadania alpha i lambda w rozwiązaniu są zamienione miejscami.
tstart = 0
tend = 5
delta_t = [0.01, 0.1, 1.0]
y0 = 1
alpha = 1
lam = 1

fig1, ax = plt.subplots(1, 2, figsize=(12, 6))
t_anlityczne = np.linspace(tstart, tend, 500)

def y_dok(t):
    return y0*np.exp(alpha/lam*(1 - np.exp(-lam*t)))

ax[0].plot(t_anlityczne, y_dok(t_anlityczne), label='analityczne', color='black')
iter = 0 
for dt in delta_t:
    t_euler = np.arange(tstart, tend + dt/2, dt)
    y_euler = np.zeros(len(t_euler))
    y_euler[0] = y0

    for i in range(len(y_euler)-1):
        t_n = t_euler[i]
        y_n = y_euler[i]
        k1 = alpha*np.exp(-lam*t_n)*y_n
        y_euler[i+1] = y_n + dt*k1
        i

    ax[0].plot(t_euler, y_euler, '--', label=f'Euler dt={dt}')
    ax[1].semilogy(t_euler, abs(y_euler-y_dok(t_euler)), label=f'błąd dt={dt}')

ax[0].set_title('rozwiązanie')
ax[1].set_title('błąd')
for a in ax:
    a.set_xlabel('t')
    a.grid(True)
    a.legend()
plt.show()