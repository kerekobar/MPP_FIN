"""
Несколько маятников: общее безопасное окно (эксперимент для отчёта).

Уровень «три маятника» (scene.multi_level): маятники разной длины, поэтому
периоды разные (≈ 2.0, 2.4, 2.8 с) и окна разных зон то совпадают, то нет.
Общее окно показывает, когда все три диска вне своих зон. Кубик достигает
каждой оси в разное время, поэтому непрерывный пробег проверяем отдельно.

Проверки:
  1. Периоды малых колебаний: T₀ = 2π·√(I / (M·g·d)) против периода по симуляции
     (RK4, амплитуда 2°, по пересечениям нуля).
  2. Пересечение интервалов (safe_interval.intersect_intervals) совпадает
     с прямой проверкой «все запасы m_i > 0» на каждом шаге.

Запуск:  python experiment_multi.py   → figures/multi.png
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from config_experiments import (
    CHECK_REL_TOL, FIG_DIR, FIG_DPI, GRID_ALPHA, LEGEND_FONT_SIZE, LINE_WIDTH, MULTI_PASS_DELAY,
)
from integrators import rk4, semi_implicit_euler
from safe_interval import free_intervals, intersect_intervals, zone_margin
from scene import MULTI, PASSED, Scene, multi_level

T_TOTAL = 30.0              # длительность расчёта окон, с
SMALL_ANGLE_DEG = 2.0       # амплитуда для проверки периода, градусы
PERIOD_TIME = 30.0          # время счёта для периода, с
RUN_DELAYS = (0.0, MULTI_PASS_DELAY)  # старт сразу и после ожидания, с
EVENT_TIME_ABS_TOL = 1e-9   # допустимая абсолютная ошибка времени удара или финиша, с

FIG_SIZE = (12, 6.5)        # ширина и высота рисунка, дюймы
PANEL_HEIGHTS = (2, 1)      # график углов занимает вдвое больше высоты, чем полосы окон
BAR_HEIGHT = 0.7            # высота полосы окон в долях расстояния между строками
BLOCKED_ALPHA = 0.35        # непрозрачность фона занятых интервалов


def measured_period(pendulum) -> float:
    """Период по пересечениям нуля сверху вниз (без трения, малый угол), с."""
    damping = pendulum.damping
    pendulum.damping = 0.0
    theta, omega, t = math.radians(SMALL_ANGLE_DEG), 0.0, 0.0
    crossings = []
    for _ in range(int(PERIOD_TIME / config.DT)):
        prev = theta
        theta, omega = rk4(theta, omega, pendulum.angular_acceleration, config.DT, t)
        t += config.DT
        if prev > 0.0 >= theta:
            crossings.append(t - config.DT * theta / (theta - prev))   # интерполяция нуля
    pendulum.damping = damping
    return (crossings[-1] - crossings[0]) / (len(crossings) - 1)


def check_runs() -> None:
    """Сравнить прогноз по траекториям с реальным игровым циклом без прыжков."""
    print("\n=== 3. Бег до финиша с удержанием D ===")
    print("старт, с | все зоны свободны на старте | прогноз | факт   | время события, с")
    for delay in RUN_DELAYS:
        scene = Scene(MULTI)
        for _ in range(round(delay / config.DT)):
            scene.step(0, config.DT)
        start = scene.t
        prediction = scene.predict_run()
        free = "да" if scene.zone_status().free_now else "нет"
        for _ in range(round(config.FORECAST_HORIZON / config.DT)):
            scene.step(1, config.DT)
            if scene.outcome:
                break
        assert scene.outcome is not None and scene.outcome == prediction.outcome
        assert math.isclose(scene.t, start + prediction.elapsed,
                            rel_tol=CHECK_REL_TOL, abs_tol=EVENT_TIME_ABS_TOL)
        expected = "финиш" if prediction.outcome == PASSED else "удар"
        actual = "финиш" if scene.outcome == PASSED else "удар"
        print(f"{start:8.2f} | {free:>27} | {expected:>7} | {actual:>6} | {scene.t:16.3f}")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    level = multi_level()
    traps = level.traps

    print("=== 1. Периоды маятников уровня ===")
    print(f"{'№':>2} | {'L, м':>5} | {'T₀ теор, с':>10} | {'T сим, с':>9} | {'ошибка, %':>9}")
    for i, tr in enumerate(traps):
        p = tr.pendulum
        t_sim = measured_period(p)
        print(f"{i + 1:2d} | {p.rod_length:5.2f} | {p.small_angle_period:10.4f} | {t_sim:9.4f} | "
              f"{abs(t_sim - p.small_angle_period) / p.small_angle_period * 100:9.4f}")

    # ---------- Траектории и запасы всех трёх маятников ----------
    n = int(T_TOTAL / config.DT)
    states = [(tr.theta0, config.OMEGA0) for tr in traps]
    ts, thetas, margins = [0.0], [[s[0]] for s in states], []
    margins = [[zone_margin(tr.pendulum, tr.theta0, 0.0, tr.zone_width)] for tr in traps]
    t = 0.0
    for _ in range(n):
        for i, tr in enumerate(traps):
            th, om = states[i]
            states[i] = semi_implicit_euler(th, om, tr.pendulum.angular_acceleration, config.DT, t)
        t += config.DT
        ts.append(t)
        for i, tr in enumerate(traps):
            thetas[i].append(states[i][0])
            margins[i].append(zone_margin(tr.pendulum, states[i][0], t, tr.zone_width))

    own = [free_intervals(zip(ts, m)) for m in margins]
    common = intersect_intervals(own)

    print(f"\n=== 2. Безопасные интервалы за {T_TOTAL:.0f} с ===")
    for i, iv in enumerate(own):
        share = sum(b - a for a, b in iv) / T_TOTAL
        print(f"маятник {i + 1}: окон {len(iv):2d}, свободно {share * 100:5.1f} % времени")
    share = sum(b - a for a, b in common) / T_TOTAL
    longest = max(b - a for a, b in common)
    print(f"все сразу:  окон {len(common):2d}, свободно {share * 100:5.1f} % времени, "
          f"самое длинное окно {longest:.2f} с")

    # Прямая проверка: на каждом шаге «все m_i > 0» против «t внутри общего окна»
    def inside(tt):
        return any(a <= tt <= b for a, b in common)
    mismatch = 0
    for k, tt in enumerate(ts):
        direct = all(m[k] > 0.0 for m in margins)
        if direct != inside(tt):
            mismatch += 1
    print(f"Проверка пересечения: расхождений с прямым перебором {mismatch} из {len(ts)} шагов "
          f"(допустимы только на самих границах — точки интерполяции)")
    check_runs()

    # ---------- Рисунок ----------
    fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE, sharex=True,
                             gridspec_kw={"height_ratios": PANEL_HEIGHTS})
    ax = axes[0]
    for i, tr in enumerate(traps):
        ax.plot(ts, [math.degrees(v) for v in thetas[i]], lw=LINE_WIDTH,
                label=f"маятник {i + 1}: L = {tr.pendulum.rod_length} м, "
                      f"T₀ = {tr.pendulum.small_angle_period:.2f} с")
    ax.set(ylabel="θ, °", title="Три маятника разной длины")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)

    ax = axes[1]
    rows = [(f"маятник {i + 1}", iv) for i, iv in enumerate(own)] + [("все сразу", common)]
    for row, (name, iv) in enumerate(rows):
        y = len(rows) - 1 - row
        band = (y - BAR_HEIGHT / 2, BAR_HEIGHT)
        ax.broken_barh([(0, T_TOTAL)], band, color="#d9534f", alpha=BLOCKED_ALPHA)
        ax.broken_barh([(a, b - a) for a, b in iv], band,
                       color="#2e9e4f" if name != "все сразу" else "#1a6b33")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _ in reversed(rows)])
    ax.set(xlabel="t, с", title="Зелёные интервалы показывают, когда диски находятся вне своих зон")
    ax.set_xlim(0, T_TOTAL)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "multi.png"), dpi=FIG_DPI)
    plt.close()
    print(f"\nРисунок: {FIG_DIR}/multi.png")


if __name__ == "__main__":
    main()
