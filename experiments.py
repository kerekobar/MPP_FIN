"""
Проверка физического ядра и выбор численного метода.

Эксперименты:
  1. Период: симуляция vs теория (малые углы и точная формула для больших).
  2. Энергия без сопротивления: сравнение трёх методов.
  3. Влияние шага dt на ошибку периода и дрейф энергии.
  4. Затухающие колебания: θ(t), ω(t), фазовая траектория, E(t).

Запуск:  python experiments.py   → графики в папке figures/, таблицы в консоли.
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from config_experiments import DT_VALUES, FIG_DIR, FIG_DPI, GRID_ALPHA, THIN_LINE_WIDTH
from physics import Pendulum
from integrators import METHODS, simulate, rk4, semi_implicit_euler

SMALL_ANGLE_DEG = 5.0       # «малый» угол для проверки формулы T = 2π√(I/Mgd)
LARGE_ANGLE_DEG = 60.0      # пример для оценки ошибки формулы малых колебаний, градусы
PERIOD_ANGLES_DEG = (SMALL_ANGLE_DEG, 30.0, LARGE_ANGLE_DEG, 90.0)  # амплитуды для проверки периода
AGM_ITERATIONS = 30         # число итераций арифметико-геометрического среднего для K(k)
PERIOD_DT = 0.001           # шаг RK4 при сверке периода с точной формулой, с
ENERGY_DT = 0.01            # общий шаг трёх методов при сравнении дрейфа энергии, с
CHECK_DURATION = 20.0       # длительность проверочных прогонов, с

# Ширина и высота рисунков в дюймах.
ENERGY_FIG_SIZE = (9, 5)
DT_FIG_SIZE = (12, 5)
DAMPED_FIG_SIZE = (12, 8)


def measure_period(t, theta):
    """Период по моментам перехода θ через ноль снизу вверх (с линейной интерполяцией)."""
    crossings = []
    for i in range(1, len(theta)):
        if theta[i - 1] < 0 <= theta[i]:
            frac = -theta[i - 1] / (theta[i] - theta[i - 1])
            crossings.append(t[i - 1] + frac * (t[i] - t[i - 1]))
    if len(crossings) < 2:
        return float("nan")
    return (crossings[-1] - crossings[0]) / (len(crossings) - 1)


def exact_period(small_period, theta0):
    """
    Точный период при амплитуде θ0 (без затухания):
    T = T0 · 2K(k)/π,  k = sin(θ0/2), K — полный эллиптический интеграл 1-го рода.
    K считается через среднее арифметико-геометрическое: K = π / (2·AGM(1, cos(θ0/2))).
    """
    a, b = 1.0, math.cos(theta0 / 2)
    for _ in range(AGM_ITERATIONS):
        a, b = (a + b) / 2, math.sqrt(a * b)
    return small_period / a


def no_damping_pendulum():
    p = Pendulum()
    p.damping = 0.0
    return p


def exp_period():
    print(f"\n=== 1. Период колебаний (b = 0, RK4, dt = {PERIOD_DT} с) ===")
    p = no_damping_pendulum()
    T0 = p.small_angle_period
    print(f"I = {p.inertia:.4f} кг·м²,  M = {p.mass:.2f} кг,  d = {p.com_distance:.4f} м")
    print(f"Теоретический период малых колебаний T0 = {T0:.4f} с")
    print(f"{'θ0, °':>6} | {'T сим, с':>9} | {'T теор, с':>9} | {'ошибка, %':>9}")
    for deg in PERIOD_ANGLES_DEG:
        th0 = math.radians(deg)
        t, th, _, _ = simulate(p, th0, 0.0, PERIOD_DT, CHECK_DURATION, rk4)
        T_sim = measure_period(t, th)
        T_th = exact_period(T0, th0)
        print(f"{deg:6.0f} | {T_sim:9.4f} | {T_th:9.4f} | {abs(T_sim - T_th) / T_th * 100:9.4f}")
    error_pct = (exact_period(T0, math.radians(LARGE_ANGLE_DEG)) / T0 - 1) * 100
    print("(для больших углов теория — точная формула через эллиптический интеграл;"
          f" формула T0 при {LARGE_ANGLE_DEG:g}° ошиблась бы на {error_pct:.1f} %)")


def exp_energy_methods():
    print(f"\n=== 2. Сохранение энергии без сопротивления "
          f"(θ0 = {config.THETA0_DEG:g}°, dt = {ENERGY_DT} с) ===")
    p = no_damping_pendulum()
    plt.figure(figsize=ENERGY_FIG_SIZE)
    for name, method in METHODS.items():
        t, _, _, E = simulate(p, config.THETA0, 0.0, ENERGY_DT, CHECK_DURATION, method)
        rel = [(e - E[0]) / E[0] * 100 for e in E]
        print(f"{name:18}: E в конце отличается от E0 на {rel[-1]:+.3f} %,"
              f" макс. отклонение {max(abs(r) for r in rel):.3f} %")
        plt.plot(t, rel, label=name)
    plt.xlabel("t, с")
    plt.ylabel("(E − E₀)/E₀, %")
    plt.title(f"Энергия без сопротивления, dt = {ENERGY_DT} с")
    plt.grid(alpha=GRID_ALPHA)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "energy_methods.png"), dpi=FIG_DPI)
    plt.close()


def exp_dt():
    print(f"\n=== 3. Влияние шага dt (b = 0, θ0 = {config.THETA0_DEG:g}°, {CHECK_DURATION:g} с) ===")
    p = no_damping_pendulum()
    T_ref = exact_period(p.small_angle_period, config.THETA0)
    header = f"{'метод':18} | " + " | ".join(f"dt={dt:<6}" for dt in DT_VALUES)
    results = {}
    for name, method in METHODS.items():
        period_err, energy_err = [], []
        for dt in DT_VALUES:
            t, th, _, E = simulate(p, config.THETA0, 0.0, dt, CHECK_DURATION, method)
            T_sim = measure_period(t, th)
            period_err.append(abs(T_sim - T_ref) / T_ref * 100)
            energy_err.append(max(abs(e - E[0]) for e in E) / E[0] * 100)
        results[name] = (period_err, energy_err)

    for label, idx in [("Ошибка периода, %", 0), ("Макс. отклонение энергии, %", 1)]:
        print(f"\n{label}")
        print(header)
        for name, vals in results.items():
            print(f"{name:18} | " + " | ".join(f"{v:9.4g}" for v in vals[idx]))

    fig, axes = plt.subplots(1, 2, figsize=DT_FIG_SIZE)
    for name, (perr, eerr) in results.items():
        axes[0].loglog(DT_VALUES, perr, "o-", label=name)
        axes[1].loglog(DT_VALUES, eerr, "o-", label=name)
    axes[0].set_title("Ошибка периода")
    axes[0].set_ylabel("%")
    axes[1].set_title(f"Макс. отклонение энергии за {CHECK_DURATION:g} с")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("dt, с")
        ax.grid(alpha=GRID_ALPHA, which="both")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dt_influence.png"), dpi=FIG_DPI)
    plt.close()


def exp_damped():
    print(f"\n=== 4. Затухающие колебания (b = {config.DAMPING} Н·м·с,"
          f" полунеявный Эйлер, dt = {config.DT} с) ===")
    p = Pendulum()
    t, th, om, E = simulate(p, config.THETA0, config.OMEGA0, config.DT, config.T_END,
                            semi_implicit_euler)
    th_deg = [math.degrees(x) for x in th]
    # теоретическое время затухания амплитуды в e раз: τ = 2I/b
    tau = 2 * p.inertia / p.damping
    print(f"Время затухания амплитуды в e раз τ = 2I/b = {tau:.1f} с")
    print(f"Энергия: E0 = {E[0]:.1f} Дж, через {config.T_END:.0f} с E = {E[-1]:.1f} Дж"
          f" ({E[-1] / E[0] * 100:.1f} %)")

    fig, axes = plt.subplots(2, 2, figsize=DAMPED_FIG_SIZE)
    axes[0, 0].plot(t, th_deg)
    env = [math.degrees(config.THETA0) * math.exp(-ti / tau) for ti in t]
    axes[0, 0].plot(t, env, "--", color="gray", label="огибающая θ0·e^(−t/τ)")
    axes[0, 0].plot(t, [-e for e in env], "--", color="gray")
    axes[0, 0].set(xlabel="t, с", ylabel="θ, °", title="Угол")
    axes[0, 0].legend()
    axes[0, 1].plot(t, om, color="tab:orange")
    axes[0, 1].set(xlabel="t, с", ylabel="ω, рад/с", title="Угловая скорость")
    axes[1, 0].plot(th_deg, om, color="tab:green", lw=THIN_LINE_WIDTH)
    axes[1, 0].set(xlabel="θ, °", ylabel="ω, рад/с", title="Фазовая траектория")
    axes[1, 1].plot(t, E, color="tab:red")
    axes[1, 1].set(xlabel="t, с", ylabel="E, Дж", title="Полная механическая энергия")
    for ax in axes.flat:
        ax.grid(alpha=GRID_ALPHA)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "damped_motion.png"), dpi=FIG_DPI)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    exp_period()
    exp_energy_methods()
    exp_dt()
    exp_damped()
    print(f"\nГрафики сохранены в папку {FIG_DIR}/")
