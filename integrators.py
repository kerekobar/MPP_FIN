"""
Численные методы интегрирования уравнения θ'' = f(θ, ω).

Каждый метод делает один шаг dt из момента t и возвращает новые (θ, ω).
accel — функция f(θ, ω, t), возвращающая угловое ускорение. Время t нужно,
когда ускорение явно зависит от времени (периодический привод); если не
зависит — t просто не используется.
Методы годятся для любой пары «координата — скорость» (их же использует кубик-игрок).
"""

from typing import Callable

Accel = Callable[[float, float, float], float]


def explicit_euler(theta: float, omega: float, accel: Accel, dt: float, t: float = 0.0):
    """
    Явный метод Эйлера, порядок точности 1.
    Обе величины обновляются по значениям в начале шага.
    Без трения энергия систематически растёт — метод неустойчив для колебаний.
    """
    alpha = accel(theta, omega, t)
    return theta + omega * dt, omega + alpha * dt


def semi_implicit_euler(theta: float, omega: float, accel: Accel, dt: float, t: float = 0.0):
    """
    Полунеявный (симплектический) метод Эйлера, порядок 1.
    Сначала обновляется скорость, затем угол — уже по НОВОЙ скорости.
    Энергия колеблется около истинного значения, но не уходит со временем.
    Дешёвый и устойчивый — основной метод для игровой сцены.
    """
    omega_new = omega + accel(theta, omega, t) * dt
    theta_new = theta + omega_new * dt
    return theta_new, omega_new


def rk4(theta: float, omega: float, accel: Accel, dt: float, t: float = 0.0):
    """
    Классический метод Рунге–Кутты 4-го порядка.
    Четыре вычисления ускорения за шаг (в начале, дважды в середине и в конце шага),
    высокая точность — используется как эталон.
    """
    t_mid, t_end = t + dt / 2, t + dt
    k1_t, k1_w = omega, accel(theta, omega, t)
    k2_t, k2_w = omega + k1_w * dt / 2, accel(theta + k1_t * dt / 2, omega + k1_w * dt / 2, t_mid)
    k3_t, k3_w = omega + k2_w * dt / 2, accel(theta + k2_t * dt / 2, omega + k2_w * dt / 2, t_mid)
    k4_t, k4_w = omega + k3_w * dt, accel(theta + k3_t * dt, omega + k3_w * dt, t_end)
    theta_new = theta + dt / 6 * (k1_t + 2 * k2_t + 2 * k3_t + k4_t)
    omega_new = omega + dt / 6 * (k1_w + 2 * k2_w + 2 * k3_w + k4_w)
    return theta_new, omega_new


METHODS = {
    "Явный Эйлер": explicit_euler,
    "Полунеявный Эйлер": semi_implicit_euler,
    "RK4": rk4,
}


def simulate(pendulum, theta0: float, omega0: float, dt: float, t_end: float, method=rk4):
    """
    Прогоняет симуляцию и возвращает списки t, θ, ω, E.
    """
    n_steps = int(round(t_end / dt))
    t, th, om, en = [0.0], [theta0], [omega0], [pendulum.total_energy(theta0, omega0)]
    theta, omega = theta0, omega0
    for i in range(1, n_steps + 1):
        theta, omega = method(theta, omega, pendulum.angular_acceleration, dt, (i - 1) * dt)
        t.append(i * dt)
        th.append(theta)
        om.append(omega)
        en.append(pendulum.total_energy(theta, omega))
    return t, th, om, en
