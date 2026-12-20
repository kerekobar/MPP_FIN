"""
Проверка модели удара (impact.py) — эксперимент для отчёта.

Для нескольких положений «диск — кубик» и коэффициентов восстановления e
делается один удар и сверяется с теорией:
  1. u'/u = −e            — определение коэффициента восстановления;
  2. ΔK = −½(1 − e²)·m_эфф·u²  — потеря кинетической энергии (при e = 1 — ноль);
  3. I·Δω + r × (m·Δv) = 0 — моменты импульсов, переданных маятнику и кубику
     относительно оси, равны и противоположны (третий закон Ньютона).
     Если кубик прижат к полу, пол даёт свой импульс, и баланс выполняться
     не должен: остаток — это момент импульса, полученного от пола.

Запуск:  python experiment_impact.py   → таблица в консоли.
"""

import math
from functools import partial

import config
from config_experiments import CHECK_REL_TOL, RESTITUTIONS, SIDE_OVERLAP
from impact import find_contact, resolve_impact
from physics import Pendulum
from player import Player

# В обоих ударах в угол скорость задаём долей скорости в нижней точке.
CORNER_OMEGA_RATIO = 0.9    # отношение угловой скорости к ω_max
GROUND_ANGLE = 0.3          # угол маятника при ударе в прижатый к полу кубик, рад
GROUND_OFFSET_X = 0.25      # сдвиг левой грани кубика вправо от центра диска, м
AIR_ANGLE = 0.4             # угол маятника при ударе в угол кубика в воздухе, рад
AIR_OFFSET_X = 0.29         # сдвиг левой грани для контакта в воздухе, м
AIR_GAP = 0.10              # зазор под кубиком при ударе диском, м
ROD_OVERLAP = 0.001         # начальное перекрытие стержня и кубика, м
ROD_GAP = 0.98              # зазор под кубиком для удара только стержнем, м

# Абсолютные допуски важны при нулевой скорости после удара или нулевой потере энергии.
SPEED_ABS_TOL = 1e-10      # нормальная составляющая относительной скорости, м/с
ENERGY_ABS_TOL = 1e-10     # изменение кинетической энергии, Дж


def make_player(left: float, bottom: float) -> Player:
    """Кубик в заданном месте, неподвижный."""
    p = Player()
    p.x = left + p.half
    p.y = bottom + p.half
    p.vx = p.vy = 0.0
    p.on_ground = bottom <= -config.FLOOR_DEPTH
    return p


def scenarios(pendulum: Pendulum):
    """Сценарии удара. За ω_max берём скорость внизу при старте из покоя с угла θ₀."""
    omega_max = math.sqrt(2 * pendulum.total_energy(config.THETA0, 0.0) / pendulum.inertia)
    corner_omega = omega_max * CORNER_OMEGA_RATIO
    floor = -config.FLOOR_DEPTH
    r = pendulum.disk_radius

    # 1. Нижняя точка, кубик на полу справа, удар горизонтально в бок
    cx, _ = pendulum.blade_position(0.0)
    yield ("в бок, на полу", 0.0, omega_max,
           partial(make_player, cx + r - SIDE_OVERLAP, floor))

    # 2. Диск поднимается справа, бьёт кубик в верхний угол сверху — кубик прижат к полу
    cx, _ = pendulum.blade_position(GROUND_ANGLE)
    yield ("в угол сверху, на полу", GROUND_ANGLE, corner_omega,
           partial(make_player, cx + GROUND_OFFSET_X, floor))

    # 3. Поднимаем кубик над полом, сохраняя контакт с верхним углом.
    cx, _ = pendulum.blade_position(AIR_ANGLE)
    yield (f"в воздухе, зазор {AIR_GAP * 100:g} см", AIR_ANGLE, corner_omega,
           partial(make_player, cx + AIR_OFFSET_X, floor + AIR_GAP))

    # 4. Кубик выше диска. Вертикальный стержень ударяет по левой грани.
    yield ("стержень, в воздухе", 0.0, omega_max,
           partial(make_player, config.ROD_WIDTH / 2 - ROD_OVERLAP, floor + ROD_GAP))


def main() -> None:
    pendulum = Pendulum()
    m = config.PLAYER_MASS
    print(f"I = {pendulum.inertia:.3f} кг·м², m_кубика = {m} кг\n")
    header = (f"{'случай':<24}{'e':>4}{'J, Н·с':>9}{'ω до':>8}{'ω после':>9}"
              f"{'v кубика':>17}{'u′/u':>8}{'ΔK, Дж':>9}{'ΔK теор.':>10}{'баланс L':>10}")
    print(header)
    print("-" * len(header))

    for name, theta, omega, make in scenarios(pendulum):
        for e in RESTITUTIONS:
            player = make()
            assert player.on_ground == (player.bottom == -config.FLOOR_DEPTH)
            contact = find_contact(pendulum, theta, player)
            assert contact is not None, "в сценарии тела должны касаться"
            vx0, vy0 = player.vx, player.vy

            omega_new, imp = resolve_impact(pendulum, omega, player, contact, e)
            assert imp is not None, "в сценарии тела должны сближаться"

            dk = imp.ke_after - imp.ke_before
            dk_theory = -0.5 * (1 - e ** 2) * imp.m_eff * imp.u_before ** 2
            assert math.isclose(imp.u_after, -e * imp.u_before,
                                rel_tol=CHECK_REL_TOL, abs_tol=SPEED_ABS_TOL)
            assert math.isclose(dk, dk_theory, rel_tol=CHECK_REL_TOL, abs_tol=ENERGY_ABS_TOL)

            # Баланс моментов относительно оси: I·Δω + r_P × (m·Δv)
            rx, ry = imp.point
            dpx, dpy = m * (player.vx - vx0), m * (player.vy - vy0)
            balance = pendulum.inertia * (omega_new - omega) + (rx * dpy - ry * dpx)

            v = f"({player.vx:+.2f},{player.vy:+.2f})"
            label = name + (" *" if imp.floor_locked else "")
            print(f"{label:<24}{e:>4.1f}{imp.impulse:>9.2f}{omega:>8.3f}{omega_new:>9.3f}"
                  f"{v:>17}{imp.u_after / imp.u_before:>8.3f}{dk:>9.3f}{dk_theory:>10.3f}"
                  f"{balance:>10.1e}")
        print()

    print("* — кубик прижат к полу: вертикальную часть импульса принимает пол,")
    print("    поэтому «баланс L» ≠ 0 — это момент импульса, переданного полом.")


if __name__ == "__main__":
    main()
