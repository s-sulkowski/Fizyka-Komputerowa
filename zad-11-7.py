import matplotlib.pyplot as plt
import numpy as np

omega = 1
tstart = 0
tend = 20
delta_t = [0.01, 0.001]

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
    plt.plot(t_euler, x_euler, label=f'Euler dt={dt}')

plt.xlabel('t')
plt.ylabel('x(t)')
plt.grid(True)
plt.legend()
plt.show()