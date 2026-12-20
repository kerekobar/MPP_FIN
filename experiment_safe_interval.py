"""
Безопасный интервал зоны прохода — эксперимент для отчёта.

  1. Аналитика: зона свободна при |θ| > θ_крит = arcsin((W/2 + R) / L).
  2. Окна по времени при затухании (b = DAMPING, полунеявный Эйлер, dt = DT):
     таблица окон и проверка, что окно соответствует фактическому положению
     маятника — на границах окна |θ| = θ_крит.
  3. Влияние шага dt: окна, посчитанные с разными dt, сравниваются с эталоном
     (RK4 с очень мелким шагом) — сдвиг границ и доля времени с неверным статусом.
  4. Рисунок figures/safe_interval.png.

Запуск:  python experiment_safe_interval.py
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from config_experiments import DT_VALUES, FIG_DIR, FIG_DPI, GRID_ALPHA, LINE_WIDTH, MARKER_SIZE
from integrators import rk4, semi_implicit_euler, simulate
from physics import Pendulum
from safe_interval import critical_angle, free_intervals, zone_margin

DURATION = 40.0                         # длительность прогона, с (окна успевают исчезнуть)
REF_DT = 0.0005                         # шаг эталона, с
STATUS_PROBE_DT = 4 * REF_DT            # сравниваем статус каждый четвёртый шаг эталона, с
SHOW_WINDOWS = 8                        # сколько первых окон показать в таблице

FIG_SIZE = (11, 7)                      # ширина и высота рисунка, дюймы
WINDOW_MARKER_SIZE = 4                  # размер точек для окон игровой модели, пункты
WINDOW_ALPHA = 0.2                      # непрозрачность заливки свободных интервалов


def windows(pendulum: Pendulum, dt: float, method):
    """Траектория и безопасные интервалы за DURATION секунд."""
    t, th, _, _ = simulate(pendulum, config.THETA0, config.OMEGA0, dt, DURATION, method)
    margins = [zone_margin(pendulum, x, ti) for ti, x in zip(t, th)]
    return t, th, free_intervals(zip(t, margins))


def theta_at(t_list, th_list, tq: float) -> float:
    """θ в момент tq линейной интерполяцией по равномерной сетке."""
    dt = t_list[1] - t_list[0]
    i = min(int(tq / dt), len(t_list) - 2)
    frac = (tq - t_list[i]) / dt
    return th_list[i] + frac * (th_list[i + 1] - th_list[i])


def status_mismatch(intervals, ref_intervals, horizon: float, probe_dt: float) -> float:
    """Доля времени, когда статус «свободно/занято» отличается от эталонного, %."""
    def free_at(iv, tq):
        return any(a < tq < b for a, b in iv)
    n = int(horizon / probe_dt)
    bad = sum(free_at(intervals, k * probe_dt) != free_at(ref_intervals, k * probe_dt)
              for k in range(n))
    return bad / n * 100


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    p = Pendulum()
    crit = critical_angle(p)

    print("=== 1. Безопасное положение (по геометрии) ===")
    s = (config.PASS_ZONE_WIDTH / 2 + p.disk_radius) / p.rod_length
    print(f"W = {config.PASS_ZONE_WIDTH} м, R = {p.disk_radius} м, L = {p.rod_length} м")
    print(f"sin θ_крит = (W/2 + R)/L = {s:.4f}  →  θ_крит = {math.degrees(crit):.3f}°")
    print(f"зона свободна при {math.degrees(crit):.2f}° < |θ| < {180 - math.degrees(crit):.2f}°")

    print(f"\n=== 2. Безопасные интервалы во времени "
          f"(b = {p.damping} Н·м·с, полунеявный Эйлер, dt = {config.DT} с) ===")
    t, th, iv = windows(p, config.DT, semi_implicit_euler)
    print(f"{'№':>3} | {'начало, с':>9} | {'конец, с':>9} | {'длит., с':>8} | "
          f"{'|θ| на границах, °':>20}")
    worst = 0.0
    for k, (a, b) in enumerate(iv, 1):
        ends = [abs(math.degrees(theta_at(t, th, x))) for x in (a, b) if 0 < x < t[-1]]
        worst = max([worst] + [abs(e - math.degrees(crit)) for e in ends])
        if k <= SHOW_WINDOWS:
            print(f"{k:3d} | {a:9.3f} | {b:9.3f} | {b - a:8.3f} | "
                  + "  ".join(f"{e:8.3f}" for e in ends))
    print(f"... всего окон: {len(iv)}; последнее закрывается в t = {iv[-1][1]:.2f} с — "
          f"дальше амплитуда меньше θ_крит и зона не освобождается")
    print(f"Соответствие положению: на всех границах |θ| = θ_крит с точностью "
          f"{worst:.4f}° (θ_крит = {math.degrees(crit):.3f}°)")

    print(f"\n=== 3. Влияние шага dt на безопасные интервалы "
          f"(эталон — RK4, dt = {REF_DT} с) ===")
    t_ref, _, iv_ref = windows(p, REF_DT, rk4)
    print(f"{'dt, с':>7} | {'окон':>4} | {'макс. сдвиг границ, мс':>22} | "
          f"{'неверный статус, % времени':>27}")
    for dt in DT_VALUES:
        _, _, iv_dt = windows(p, dt, semi_implicit_euler)
        common = min(len(iv_dt), len(iv_ref))
        shift = max(max(abs(a - ar), abs(b - br))
                    for (a, b), (ar, br) in zip(iv_dt[:common], iv_ref[:common]))
        mism = status_mismatch(iv_dt, iv_ref, DURATION, STATUS_PROBE_DT)
        print(f"{dt:7.3f} | {len(iv_dt):4d} | {shift * 1000:22.1f} | {mism:27.3f}")
    print(f"(эталон: {len(iv_ref)} окон)")

    # ---------- Рисунок ----------
    fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE, sharex=True)
    ax = axes[0]
    ax.plot(t, [math.degrees(x) for x in th], lw=LINE_WIDTH, label="θ(t)")
    for sign in (1, -1):
        ax.axhline(sign * math.degrees(crit), ls="--", color="tab:green", lw=LINE_WIDTH)
    for k, (a, b) in enumerate(iv):
        ax.axvspan(a, b, color="tab:green", alpha=WINDOW_ALPHA,
                   label="диск вне зоны" if k == 0 else None)
    ax.set(ylabel="θ, °", title=f"Интервалы, когда диск находится вне зоны прохода "
                                 f"(|θ| > θ_крит = {math.degrees(crit):.1f}°)")
    ax.legend(loc="upper right")
    ax.grid(alpha=GRID_ALPHA)

    ax = axes[1]
    ax.plot([a for a, _ in iv], [b - a for a, b in iv], "o-", ms=WINDOW_MARKER_SIZE,
            label=f"полунеявный Эйлер, dt = {config.DT} с")
    ax.plot([a for a, _ in iv_ref], [b - a for a, b in iv_ref], ".", color="black", ms=MARKER_SIZE,
            label=f"эталон RK4, dt = {REF_DT} с")
    ax.set(xlabel="t (начало окна), с", ylabel="длительность окна, с",
           title="Окна сокращаются из-за затухания")
    ax.legend()
    ax.grid(alpha=GRID_ALPHA)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "safe_interval.png"), dpi=FIG_DPI)
    plt.close()
    print(f"\nРисунок: {FIG_DIR}/safe_interval.png")


if __name__ == "__main__":
    main()
