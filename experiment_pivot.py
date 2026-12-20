"""
Движущийся подвес — проверка вывода уравнения (эксперимент для отчёта).

Уравнение с движущейся осью (вывод — в physics.py):
    I·θ'' = −M·g·d·sin θ − b·θ' − M·d·a_о(t)·cos θ.

Проверки, независимые от самого вывода:
  1. Постоянное ускорение оси a. В системе оси на тело действует «эффективная
     гравитация» g_эфф = (−a, −g); маятник с трением успокаивается вдоль неё:
         θ_равн = −arctan(a / g)
     — ответ из статики, не зависит ни от I, ни от b.
  2. Малые колебания оси x_о = A_о·sin(Ω_о·t). При малых θ (cos θ ≈ 1) член
     −M·d·a_о = M·d·A_о·Ω_о²·sin(Ω_о·t) — это привод с амплитудой M·d·A_о·Ω_о²,
     растущей с частотой. Установившаяся амплитуда
         A(Ω_о) = M·d·A_о·Ω_о² / √((M·g·d − I·Ω_о²)² + (b·Ω_о)²).
  3. Удар кубика о диск, когда ось едет: скорость точки диска = v_оси + ω × r.
     Должно выполняться u′/u = −e (закон удара), энергия — в системе оси.
  4. A_о = 0 — уравнение исходное (проверено побайтным сравнением вывода experiments.py).

Запуск:  python experiment_pivot.py   → figures/pivot.png
"""

import math
import os
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from config_experiments import (
    COARSE_RATIOS, FIG_DIR, FIG_DPI, GRID_ALPHA, LINE_WIDTH, MARKER_SIZE, MEASURE_TIME as SHAKE_MEASURE,
    PIVOT_FINE_RATIOS, RESTITUTIONS, SETTLE_TIME as SHAKE_SETTLE, SIDE_OVERLAP, TABLE_RATIOS,
    SWEEP_FIG_SIZE, THIN_LINE_WIDTH,
)
from impact import find_contact, resolve_impact
from integrators import rk4, semi_implicit_euler
from physics import Pendulum
from player import Player

CONST_ACCELS = (1.0, 3.0, 5.0, config.G)  # ускорения оси, м/с². При a = g наклон равен −45°.
SETTLE_DAMPING = 10.0                  # сильное трение, чтобы быстро успокоиться, Н·м·с
SETTLE_TIME = 60.0                     # время успокоения, с (τ = 2I/b ≈ 7 с)
SHAKE_AMPLITUDE = 0.01                 # размах малых колебаний оси A_о, м (пик ≈ 12° — линейная область)

# Удар в нижней точке при разных направлениях движения оси.
IMPACT_PIVOT_AMPLITUDE = 0.5           # амплитуда смещения оси, м
IMPACT_PIVOT_FREQUENCY = 1.5           # угловая частота оси, рад/с
IMPACT_OMEGA = 1.5                     # угловая скорость маятника до удара, рад/с
IMPACT_TIMES = (0.0, 1.0, 2.1)        # моменты удара, с. Ось едет вправо, почти стоит, едет влево.


@dataclass
class ConstAccelPendulum(Pendulum):
    """Маятник, ось которого движется с постоянным горизонтальным ускорением."""
    const_accel: float = 0.0           # a, м/с²

    def pivot_acceleration(self, t: float) -> float:
        return self.const_accel


def settle_angle(a: float):
    """Угол, на котором маятник успокаивается при ускорении оси a; и траектория."""
    p = ConstAccelPendulum(const_accel=a, damping=SETTLE_DAMPING)
    theta, omega, t = 0.0, 0.0, 0.0
    ts, ths = [], []
    for _ in range(int(SETTLE_TIME / config.DT)):
        theta, omega = rk4(theta, omega, p.angular_acceleration, config.DT, t)
        t += config.DT
        ts.append(t)
        ths.append(math.degrees(theta))
    return theta, ts, ths


def shake_amplitude(p: Pendulum, w: float) -> float:
    """Установившаяся амплитуда при колебаниях оси с частотой w, рад."""
    p.pivot_frequency = w
    theta, omega, t = 0.0, 0.0, 0.0
    amp = 0.0
    n_settle = int(SHAKE_SETTLE / config.DT)
    for i in range(int((SHAKE_SETTLE + SHAKE_MEASURE) / config.DT)):
        theta, omega = semi_implicit_euler(theta, omega, p.angular_acceleration, config.DT, t)
        t += config.DT
        if i >= n_settle:
            amp = max(amp, abs(theta))
    return amp


def shake_theory(p: Pendulum, w: float) -> float:
    k = p.mass * p.g * p.com_distance
    return (p.mass * p.com_distance * SHAKE_AMPLITUDE * w * w
            / math.hypot(k - p.inertia * w * w, p.damping * w))


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    print(f"=== 1. Постоянное ускорение оси (b = {SETTLE_DAMPING} Н·м·с, RK4) ===")
    print(f"{'a, м/с²':>8} | {'θ сим, °':>9} | {'−arctan(a/g), °':>16} | {'ошибка, °':>9}")
    traces = []
    for a in CONST_ACCELS:
        th, ts, ths = settle_angle(a)
        th_theory = -math.degrees(math.atan(a / config.G))
        traces.append((a, ts, ths, th_theory))
        print(f"{a:8.2f} | {math.degrees(th):9.4f} | {th_theory:16.4f} | "
              f"{abs(math.degrees(th) - th_theory):9.2e}")

    print(f"\n=== 2. Колебания оси A_о = {SHAKE_AMPLITUDE * 100:.0f} см "
          f"(b = {config.DAMPING} Н·м·с, полунеявный Эйлер, dt = {config.DT} с) ===")
    p = Pendulum(pivot_amplitude=SHAKE_AMPLITUDE)
    w0 = p.natural_frequency
    grid = sorted({w0 * ratio for ratio in COARSE_RATIOS + PIVOT_FINE_RATIOS})
    sim = [shake_amplitude(p, w) for w in grid]
    theory = [shake_theory(p, w) for w in grid]
    i_s = max(range(len(grid)), key=lambda k: sim[k])
    i_t = max(range(len(grid)), key=lambda k: theory[k])
    print(f"пик: симуляция {math.degrees(sim[i_s]):.2f}° при {grid[i_s] / w0:.3f}·ω₀, "
          f"теория {math.degrees(theory[i_t]):.2f}° при {grid[i_t] / w0:.3f}·ω₀")
    print(f"{'Ω_о/ω₀':>7} | {'A сим, °':>9} | {'A теор, °':>9} | {'расхожд., %':>11}")
    for target in TABLE_RATIOS:
        i = min(range(len(grid)), key=lambda k: abs(grid[k] / w0 - target))
        a_s, a_t = math.degrees(sim[i]), math.degrees(theory[i])
        print(f"{grid[i] / w0:7.3f} | {a_s:9.3f} | {a_t:9.3f} | {(a_s - a_t) / a_t * 100:11.2f}")

    print(f"\n=== 3. Удар при движущейся оси (A_о = {IMPACT_PIVOT_AMPLITUDE} м, "
          f"Ω_о = {IMPACT_PIVOT_FREQUENCY} рад/с) ===")
    print(f"{'t, с':>5} | {'v_оси, м/с':>10} | {'e':>4} | {'u, м/с':>7} | {'u′/u':>7} | {'ΔK, Дж':>7}")
    p = Pendulum(pivot_amplitude=IMPACT_PIVOT_AMPLITUDE, pivot_frequency=IMPACT_PIVOT_FREQUENCY)
    for t in IMPACT_TIMES:
        for e in RESTITUTIONS:
            theta, omega = 0.0, IMPACT_OMEGA
            cx, cy = p.blade_world(theta, t)
            player = Player()
            # кубик в воздухе справа от диска, по ходу его движения, чуть внахлёст
            player.x = cx + p.disk_radius + player.half - SIDE_OVERLAP
            player.y = cy
            player.vx = player.vy = 0.0
            player.on_ground = False
            contact = find_contact(p, theta, player, t)
            _, imp = resolve_impact(p, omega, player, contact, e, t)
            print(f"{t:5.1f} | {p.pivot_velocity(t):10.3f} | {e:4.1f} | {imp.u_before:7.3f} | "
                  f"{imp.u_after / imp.u_before:7.3f} | {imp.ke_after - imp.ke_before:7.3f}")

    # ---------- Рисунок ----------
    fig, axes = plt.subplots(1, 2, figsize=SWEEP_FIG_SIZE)
    ax = axes[0]
    for a, ts, ths, th_theory in traces:
        line, = ax.plot(ts, ths, lw=LINE_WIDTH, label=f"a = {a} м/с²")
        ax.axhline(th_theory, ls="--", lw=THIN_LINE_WIDTH, color=line.get_color())
    ax.set(xlabel="t, с", ylabel="θ, °",
           title="Ось движется с постоянным ускорением: θ → −arctan(a/g) (пунктир)")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend()

    ax = axes[1]
    x = [w / w0 for w in grid]
    ax.plot(x, [math.degrees(v) for v in sim], "o", ms=MARKER_SIZE, label="симуляция")
    ax.plot(x, [math.degrees(v) for v in theory], "-", lw=LINE_WIDTH, label="теория малых углов")
    ax.set(xlabel="Ω_о / ω₀", ylabel="установившаяся амплитуда, °",
           title=f"Колебания оси с размахом {SHAKE_AMPLITUDE * 100:.0f} см")
    ax.grid(alpha=GRID_ALPHA)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "pivot.png"), dpi=FIG_DPI)
    plt.close()
    print(f"\nРисунок: {FIG_DIR}/pivot.png")


if __name__ == "__main__":
    main()
