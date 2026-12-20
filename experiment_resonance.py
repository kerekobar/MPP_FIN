"""
Периодическое внешнее воздействие и резонанс — эксперимент для отчёта.

Уравнение с приводом:  I·θ'' = −M·g·d·sin θ − b·θ' + M₀·cos(Ω·t).

После затухания переходного процесса (время порядка τ = 2I/b) маятник качается
с частотой привода Ω и установившейся амплитудой A(Ω). Для малых углов
(sin θ ≈ θ) теория вынужденных колебаний даёт
    A(Ω) = M₀ / √((M·g·d − I·Ω²)² + (b·Ω)²),
максимум — при Ω ≈ ω₀ = √(M·g·d / I), высота A_рез ≈ M₀ / (b·ω₀),
ширина пика ≈ b / I (добротность Q = I·ω₀ / b).

Опыты:
  1. Малый M₀ — амплитуда небольшая, симуляция должна совпасть с теорией.
  2. Больший M₀ — большие углы, sin θ ≠ θ: «мягкий» маятник, пик сдвигается
     к меньшим частотам и становится несимметричным (теория для малых углов
     здесь заметно ошибается — это ожидаемо).
  3. Раскачка во времени: при Ω = ω₀ амплитуда нарастает, вдали от ω₀ — нет.

Метод — полунеявный Эйлер с шагом DT (тот же, что в игре).
Запуск:  python experiment_resonance.py   → figures/resonance.png
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from config_experiments import (
    COARSE_RATIOS, DRIVE_FINE_RATIOS, FIG_DIR, FIG_DPI, GRID_ALPHA, LEGEND_FONT_SIZE,
    LINE_WIDTH, MARKER_SIZE, MEASURE_TIME, SETTLE_TIME, SWEEP_FIG_SIZE, TABLE_RATIOS, THIN_LINE_WIDTH,
)
from integrators import semi_implicit_euler
from physics import Pendulum

SMALL_TORQUE = 1.5          # «малый» M₀, Н·м (A_рез ≈ 19° — почти линейный режим)
LARGE_TORQUE = 4.0          # «большой» M₀, Н·м (A_рез по линейной теории ≈ 51°)
FREQUENCY_DIGITS = 6        # знаков после запятой в Ω (рад/с) для удаления дублей двух сеток
TRACE_TIME = 60.0           # длительность прогона для графика раскачки, с
# Каждая пара задаёт отношение Ω/ω₀ и цвет кривой раскачки.
TRACE_SERIES = ((1.0, "tab:red"), (0.7, "tab:blue"))
THEORY_ALPHA = 0.6          # непрозрачность теоретических кривых поверх точек симуляции


def frequency_grid(w0: float) -> list[float]:
    """Сетка Ω: грубая по краям, частая около ω₀ (пик узкий: ширина ~ b/I)."""
    ratios = COARSE_RATIOS + DRIVE_FINE_RATIOS
    return sorted({round(w0 * ratio, FREQUENCY_DIGITS) for ratio in ratios})


def steady_amplitude(pendulum: Pendulum, omega_drive: float) -> float:
    """Установившаяся амплитуда, рад: max |θ| за последние MEASURE_TIME секунд."""
    pendulum.drive_frequency = omega_drive
    theta, omega, t = 0.0, 0.0, 0.0
    accel, dt = pendulum.angular_acceleration, config.DT
    n_total = int((SETTLE_TIME + MEASURE_TIME) / dt)
    n_settle = int(SETTLE_TIME / dt)
    amp = 0.0
    for i in range(n_total):
        theta, omega = semi_implicit_euler(theta, omega, accel, dt, t)
        t += dt
        if i >= n_settle:
            amp = max(amp, abs(theta))
    return amp


def linear_theory(p: Pendulum, torque: float, omega_drive: float) -> float:
    """A(Ω) для малых углов, рад."""
    k = p.mass * p.g * p.com_distance
    return torque / math.hypot(k - p.inertia * omega_drive ** 2, p.damping * omega_drive)


def trace(p: Pendulum, omega_drive: float):
    """θ(t) из покоя при заданной Ω — для графика раскачки."""
    p.drive_frequency = omega_drive
    theta, omega, t = 0.0, 0.0, 0.0
    ts, ths = [], []
    for _ in range(int(TRACE_TIME / config.DT)):
        theta, omega = semi_implicit_euler(theta, omega, p.angular_acceleration, config.DT, t)
        t += config.DT
        ts.append(t)
        ths.append(math.degrees(theta))
    return ts, ths


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    p = Pendulum()
    w0 = p.natural_frequency
    print(f"I = {p.inertia:.3f} кг·м², M·g·d = {p.mass * p.g * p.com_distance:.2f} Н·м, "
          f"b = {p.damping} Н·м·с")
    print(f"ω₀ = √(M·g·d/I) = {w0:.4f} рад/с, T₀ = {2 * math.pi / w0:.3f} с, "
          f"τ = 2I/b = {2 * p.inertia / p.damping:.1f} с, Q = I·ω₀/b = {p.inertia * w0 / p.damping:.1f}")

    grid = frequency_grid(w0)
    curves = {}
    for torque in (SMALL_TORQUE, LARGE_TORQUE):
        p.drive_torque = torque
        sim = [steady_amplitude(p, w) for w in grid]
        theory = [linear_theory(p, torque, w) for w in grid]
        curves[torque] = (sim, theory)
        i_max = max(range(len(grid)), key=lambda i: sim[i])
        print(f"\n=== M₀ = {torque} Н·м ===")
        print(f"пик симуляции:  Ω = {grid[i_max]:.4f} рад/с ({grid[i_max] / w0:.3f} ω₀), "
              f"A = {math.degrees(sim[i_max]):.2f}°")
        print(f"линейная теория: Ω ≈ ω₀,  A_рез = M₀/(b·ω₀) = "
              f"{math.degrees(torque / (p.damping * w0)):.2f}°")
        print(f"{'Ω/ω₀':>6} | {'A сим, °':>9} | {'A теор, °':>9} | {'расхожд., %':>11}")
        for target in TABLE_RATIOS:
            i = min(range(len(grid)), key=lambda k: abs(grid[k] / w0 - target))
            a_s, a_t = math.degrees(sim[i]), math.degrees(theory[i])
            print(f"{grid[i] / w0:6.3f} | {a_s:9.2f} | {a_t:9.2f} | {(a_s - a_t) / a_t * 100:11.2f}")

    # ---------- Рисунок ----------
    fig, axes = plt.subplots(1, 2, figsize=SWEEP_FIG_SIZE)
    ax = axes[0]
    x = [w / w0 for w in grid]
    for torque, color in ((SMALL_TORQUE, "tab:blue"), (LARGE_TORQUE, "tab:red")):
        sim, theory = curves[torque]
        ax.plot(x, [math.degrees(a) for a in sim], "o", ms=MARKER_SIZE, color=color,
                label=f"симуляция, M₀ = {torque} Н·м")
        ax.plot(x, [math.degrees(a) for a in theory], "-", lw=LINE_WIDTH, color=color,
                alpha=THEORY_ALPHA, label=f"теория малых углов, M₀ = {torque} Н·м")
    ax.set(xlabel="Ω / ω₀", ylabel="установившаяся амплитуда, °",
           title=f"Резонансная кривая (b = {p.damping} Н·м·с)")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend(fontsize=LEGEND_FONT_SIZE)

    ax = axes[1]
    p.drive_torque = SMALL_TORQUE
    for ratio, color in TRACE_SERIES:
        ts, ths = trace(p, ratio * w0)
        ax.plot(ts, ths, lw=THIN_LINE_WIDTH, color=color, label=f"Ω = {ratio} ω₀")
    ax.set(xlabel="t, с", ylabel="θ, °",
           title=f"Раскачка из покоя, M₀ = {SMALL_TORQUE} Н·м")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "resonance.png"), dpi=FIG_DPI)
    plt.close()
    print(f"\nРисунок: {FIG_DIR}/resonance.png")


if __name__ == "__main__":
    main()
