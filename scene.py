"""
Логика сцены: уровни, маятники-ловушки, игрок, правила попытки, изменяемые параметры.
Рисование — в render.py, главный цикл и клавиши — в main.py.

Уровни:
  «Один маятник»  — основная ловушка (параметры из config), ось в начале координат.
  «Три маятника»  — усложнение: три маятника разной длины и периода подряд.
                    Подвесы движутся синхронно относительно своих средних положений.
                    Каждый занимает свою полосу шириной 2·(L + R + запас), полосы
                    не пересекаются, поэтому маятники друг друга не задевают
                    (столкновения маятников между собой не моделируются).
                    Общее окно — когда свободны все зоны сразу.

Все координаты — в метрах: x вправо, y вверх, пол на y = −FLOOR_DEPTH.
"""

import math
from copy import copy
from dataclasses import dataclass
from itertools import islice
from typing import Callable

import config
from graphs import History
from impact import Impact, find_contact, push_out, resolve_impact
from integrators import METHODS
from physics import Pendulum
from player import Player
from safe_interval import (ZoneForecast, ZoneStatus, intersect_intervals,
                           status_from_intervals)

# Методы в порядке клавиш 1, 2, 3: список пар (название, функция шага)
METHOD_LIST = list(METHODS.items())

# Исходы попытки
CAUGHT = "caught"     # задет диском или стержнем
PASSED = "passed"     # дошёл до финиша

# Уровни
SINGLE = "single"
MULTI = "multi"


class Trap:
    """Один маятник-ловушка: тело, текущее состояние, начальный угол, история и прогноз зоны."""

    def __init__(self, pendulum: Pendulum, theta0: float, reach_limit: float,
                 pivot_height: float, zone_width: float) -> None:
        self.pendulum = pendulum
        self.theta0 = theta0              # начальный угол попытки, рад
        self.reach_limit = reach_limit    # допустимый горизонтальный вылет L + R + A_о, м
        self.pivot_height = pivot_height  # высота оси над полом, м
        self.zone_width = zone_width      # ширина зоны прохода под осью, м
        self.history = History()
        self.forecast = ZoneForecast(zone_width)
        self.reset()

    def reset(self) -> None:
        self.theta, self.omega = self.theta0, config.OMEGA0   # рад, рад/с
        # E₀ относится к началу попытки, даже если на ходу изменили массу или размеры.
        self.initial_energy = self.pendulum.total_energy(self.theta, self.omega)
        self.history.clear()
        self.forecast.invalidate()


@dataclass
class Level:
    name: str
    pixels_per_meter: float     # масштаб отрисовки, пиксели/м
    half_width: float           # стены уровня на x = ±half_width, м
    start_x: float              # старт игрока, м
    finish_x: float             # финиш: центр кубика правее, м
    traps: list[Trap]


@dataclass(frozen=True)
class RunPrediction:
    """Что случится при удержании D из текущего положения кубика."""
    outcome: str | None         # PASSED, CAUGHT или None за пределами прогноза
    elapsed: float              # время от текущего кадра, с
    trap_number: int | None = None
    part: str | None = None


def single_level() -> Level:
    """Основной уровень: один маятник с параметрами из config, ось в (0, 0)."""
    trap = Trap(Pendulum(), config.THETA0, reach_limit=config.LEVEL_HALF_WIDTH,
                pivot_height=config.FLOOR_DEPTH, zone_width=config.PASS_ZONE_WIDTH)
    return Level("один маятник", config.PIXELS_PER_METER, config.LEVEL_HALF_WIDTH,
                 config.PLAYER_START_X, config.FINISH_X, [trap])


def multi_level() -> Level:
    """
    Три маятника подряд. Ширина уровня складывается из полос маятников,
    промежутков между ними и места под старт и финиш; масштаб подбирается так,
    чтобы уровень занял всю ширину сцены. Ось каждого маятника — на такой высоте,
    чтобы под диском в нижней точке оставался зазор MULTI_DISK_FLOOR_GAP.
    """
    reaches = [L + R + config.MULTI_REACH_SLACK for L, R, *_ in config.MULTI_TRAPS]
    total = (2 * config.MULTI_EDGE + 2 * sum(reaches)
             + config.MULTI_GAP * (len(reaches) - 1))
    half = total / 2
    x = -half + config.MULTI_EDGE
    traps = []
    for (L, R, m_rod, m_disk, theta0_deg), reach in zip(config.MULTI_TRAPS, reaches):
        x += reach                                    # ось — в центре своей полосы
        height = L + R + config.MULTI_DISK_FLOOR_GAP
        pendulum = Pendulum(rod_mass=m_rod, rod_length=L, disk_mass=m_disk, disk_radius=R,
                            damping=config.MULTI_DAMPING,
                            pivot_amplitude=min(config.PIVOT_AMPLITUDE, config.MULTI_REACH_SLACK),
                            pivot_x=x, pivot_y=-config.FLOOR_DEPTH + height)
        traps.append(Trap(pendulum, math.radians(theta0_deg), reach, height,
                          config.MULTI_ZONE_WIDTH))
        x += reach + config.MULTI_GAP
    return Level("три маятника", config.SCENE_WIDTH_PX / total, half,
                 start_x=-half + config.MULTI_EDGE / 2,
                 finish_x=half - config.MULTI_EDGE + config.PLAYER_SIZE / 2,
                 traps=traps)


class Scene:
    """Всё состояние сцены: уровень, маятники, игрок, время, счёт и исход попытки."""

    def __init__(self, mode: str = SINGLE) -> None:
        self.method_index = config.DEFAULT_METHOD_INDEX
        self.set_mode(mode)

    # ---------- Уровень и выбор ----------

    def set_mode(self, mode: str) -> None:
        """Загрузить уровень; счёт обнуляется."""
        self.mode = mode
        self.level = single_level() if mode == SINGLE else multi_level()
        self.player = Player(self.level.start_x, self.level.half_width)
        self.selected = 0               # выбранный маятник (для параметров и графиков)
        self.passed = 0                 # пройдено попыток
        self.caught = 0                 # проиграно попыток (задел маятник)
        self.new_round()

    def toggle_mode(self) -> None:
        self.set_mode(MULTI if self.mode == SINGLE else SINGLE)

    def select_next(self) -> None:
        self.selected = (self.selected + 1) % len(self.traps)

    @property
    def traps(self) -> list[Trap]:
        return self.level.traps

    @property
    def trap(self) -> Trap:
        """Выбранный маятник."""
        return self.traps[self.selected]

    @property
    def method(self):
        """Функция шага выбранного метода интегрирования."""
        return METHOD_LIST[self.method_index][1]

    def set_method(self, index: int) -> None:
        self.method_index = index
        self.invalidate_forecasts()

    # ---------- Попытки ----------

    def new_round(self) -> None:
        """Новая попытка: маятники из начальных условий, игрок на старте. Счёт сохраняется."""
        self.t = 0.0                    # модельное время попытки, с
        for trap in self.traps:
            trap.reset()
            trap.history.record(self.t, trap.theta, trap.omega, trap.initial_energy,
                                self.method_index)
        self.player.reset()
        self.last_impact: Impact | None = None
        self.last_impact_t = -math.inf  # модельное время последнего удара, с
        self.outcome: str | None = None # None — попытка идёт; CAUGHT или PASSED
        self.outcome_t = 0.0            # когда попытка закончилась, с

    def reset_all(self) -> None:
        """Полный сброс по R: счёт обнуляется, уровень и параметры сохраняются."""
        self.passed = self.caught = 0
        self.new_round()

    def jump(self) -> None:
        if self.outcome is None:        # после исхода игрок не управляется
            self.player.jump()

    def _finish(self, outcome: str) -> None:
        self.outcome, self.outcome_t = outcome, self.t
        if outcome == CAUGHT:
            self.caught += 1
        else:
            self.passed += 1

    # ---------- Физика ----------

    def step(self, move_dir: int, dt: float) -> None:
        """Один фиксированный шаг dt: маятники, игрок, столкновения, правила."""
        for trap in self.traps:
            # t передаём в метод: от времени зависят привод и движение оси
            trap.theta, trap.omega = self.method(
                trap.theta, trap.omega, trap.pendulum.angular_acceleration, dt, self.t)
        # Игрок живёт в том же модельном времени и тем же шагом dt.
        # После исхода попытки управление отключено, но физика идёт (видно отлёт).
        self.player.step(move_dir if self.outcome is None else 0, dt)
        self.t += dt

        # Столкновения — на каждом шаге dt: удар должен случиться в тот шаг,
        # когда тела соприкоснулись. Проверяем и диск, и стержень.
        for trap in self.traps:
            contact = find_contact(trap.pendulum, trap.theta, self.player, self.t)
            if contact is None:
                continue
            trap.omega, impact = resolve_impact(trap.pendulum, trap.omega, self.player,
                                                contact, config.RESTITUTION, self.t)
            push_out(self.player, contact)
            if impact:
                self.last_impact, self.last_impact_t = impact, self.t
            # Даже при скользящем касании, когда тела уже расходятся к концу
            # шага и импульс не нужен, обнаруженное пересечение завершает попытку.
            if self.outcome is None:
                self._finish(CAUGHT)

        # Финиш засчитывается, только если до него не задели маятник
        if self.outcome is None and self.player.x >= self.level.finish_x:
            self._finish(PASSED)

        for trap in self.traps:
            trap.history.record(self.t, trap.theta, trap.omega,
                                trap.pendulum.total_energy(trap.theta, trap.omega),
                                self.method_index)
            # Прогноз сдвигается на шаг; если удар изменил ω — он сам поймёт, что устарел
            trap.forecast.advance(trap.theta, trap.omega)

        if self.outcome and self.t - self.outcome_t >= config.ROUND_END_DELAY:
            self.new_round()

    # ---------- Безопасный интервал ----------

    def invalidate_forecasts(self) -> None:
        for trap in self.traps:
            trap.forecast.invalidate()

    def update_forecasts(self) -> None:
        """Пересчитать устаревшие прогнозы (раз в кадр, не на каждом шаге)."""
        for trap in self.traps:
            if trap.forecast.dirty:
                trap.forecast.rebuild(trap.pendulum, self.method, trap.theta, trap.omega, self.t)

    def common_intervals(self) -> list[tuple[float, float]]:
        """Моменты, когда свободны все зоны сразу (для одного маятника — его окна)."""
        return intersect_intervals([trap.forecast.intervals() for trap in self.traps])

    def zone_status(self) -> ZoneStatus:
        """Перекрывают ли проекции дисков отмеченные участки пола."""
        first = self.traps[0].forecast
        free_now = all(trap.forecast.free_now for trap in self.traps)
        return status_from_intervals(self.common_intervals(), first.t_now,
                                     first.horizon_end, free_now)

    def predict_run(self, jump: bool = False) -> RunPrediction:
        """Бежать вправо сейчас, при желании прыгнув один раз в начале.

        До первого контакта кубик не влияет на маятники, так что можно взять
        их готовые траектории из прогноза зон. Проверяем те же тела и в том же
        порядке, что и в step. Настоящие скорости, счёт и история не меняются.
        """
        self.update_forecasts()
        player = copy(self.player)
        if jump:
            player.jump()
        # Нулевая точка — сейчас. Первый шаг кубика сравниваем с точкой DT.
        tracks = [islice(tr.forecast.samples, 1, None) for tr in self.traps]
        for step, states in enumerate(zip(*tracks), 1):
            player.step(1, config.DT)
            for i, (tr, (t, theta, _, _)) in enumerate(zip(self.traps, states), 1):
                contact = find_contact(tr.pendulum, theta, player, t)
                if contact is not None:
                    return RunPrediction(CAUGHT, step * config.DT, i, contact.part)
            if player.x >= self.level.finish_x:
                return RunPrediction(PASSED, step * config.DT)
        return RunPrediction(None, config.FORECAST_HORIZON)

    @property
    def flash(self) -> bool:
        """Недавно был удар — подсвечиваем кубик и точку удара."""
        return self.t - self.last_impact_t < config.HIT_FLASH_TIME


# ---------- Параметры выбранного маятника и общие настройки подвесов ----------

@dataclass
class Param:
    label: str                                  # обозначение на экране
    unit: str                                   # единицы
    digits: int                                 # знаков после запятой
    limits: tuple[float, float, float]          # (шаг, минимум, максимум)
    get: Callable[[Trap], float]
    set: Callable[[Trap, float], None]
    restarts: bool = False                      # изменение перезапускает попытку
    shared: bool = False                        # одно значение для всех маятников
    max_for_trap: Callable[[Trap], float] | None = None


def _cap(trap: Trap, value: float, others: float) -> float:
    """
    Геометрические ограничения для L, R и A_о: диск не достаёт до пола
    (L + R ≤ высота оси − зазор) и не вылетает из своей полосы (L + R + A_о ≤ полоса).
    others — сумма двух других слагаемых.
    """
    return round(min(value, trap.reach_limit - others), config.PARAM_ROUND_DIGITS)


def _set_length(trap: Trap, v: float) -> None:
    p = trap.pendulum
    v = min(v, trap.pivot_height - config.DISK_FLOOR_CLEARANCE - p.disk_radius)
    p.rod_length = _cap(trap, v, p.disk_radius + p.pivot_amplitude)


def _set_radius(trap: Trap, v: float) -> None:
    p = trap.pendulum
    v = min(v, trap.pivot_height - config.DISK_FLOOR_CLEARANCE - p.rod_length)
    p.disk_radius = _cap(trap, v, p.rod_length + p.pivot_amplitude)


def _pivot_amplitude_limit(trap: Trap) -> float:
    """Запас между краем диска при максимальном вылете и границей его полосы."""
    p = trap.pendulum
    return max(0.0, trap.reach_limit - p.rod_length - p.disk_radius)


def _set_theta0(trap: Trap, deg: float) -> None:
    trap.theta0 = math.radians(deg)


PARAMS = [
    Param("L", "м", 2, config.EDIT_ROD_LENGTH,
          lambda tr: tr.pendulum.rod_length, _set_length),
    Param("R", "м", 2, config.EDIT_DISK_RADIUS,
          lambda tr: tr.pendulum.disk_radius, _set_radius),
    Param("m_ст", "кг", 1, config.EDIT_ROD_MASS,
          lambda tr: tr.pendulum.rod_mass, lambda tr, v: setattr(tr.pendulum, "rod_mass", v)),
    Param("m_д", "кг", 1, config.EDIT_DISK_MASS,
          lambda tr: tr.pendulum.disk_mass, lambda tr, v: setattr(tr.pendulum, "disk_mass", v)),
    Param("θ₀", "°", 0, config.EDIT_THETA0_DEG,
          lambda tr: math.degrees(tr.theta0), _set_theta0, restarts=True),
    Param("b", "Н·м·с", 2, config.EDIT_DAMPING,
          lambda tr: tr.pendulum.damping, lambda tr, v: setattr(tr.pendulum, "damping", v)),
    Param("M₀", "Н·м", 1, config.EDIT_DRIVE_TORQUE,
          lambda tr: tr.pendulum.drive_torque,
          lambda tr, v: setattr(tr.pendulum, "drive_torque", v)),
    Param("Ω", "рад/с", 2, config.EDIT_DRIVE_FREQUENCY,
          lambda tr: tr.pendulum.drive_frequency,
          lambda tr, v: setattr(tr.pendulum, "drive_frequency", v)),
    Param("A_о", "м", 2, config.EDIT_PIVOT_AMPLITUDE,
          lambda tr: tr.pendulum.pivot_amplitude,
          lambda tr, v: setattr(tr.pendulum, "pivot_amplitude", v),
          shared=True, max_for_trap=_pivot_amplitude_limit),
    Param("Ω_о", "рад/с", 2, config.EDIT_PIVOT_FREQUENCY,
          lambda tr: tr.pendulum.pivot_frequency,
          lambda tr, v: setattr(tr.pendulum, "pivot_frequency", v), shared=True),
]


def change_param(scene: Scene, param: Param, direction: int) -> None:
    """Общие параметры подвесов меняются одним шагом независимо от выбора Tab."""
    step, lo, hi = param.limits
    targets = scene.traps if param.shared else [scene.trap]
    if param.max_for_trap is not None:
        # Ограничиваем амплитуду один раз, иначе при разных L и R оси разойдутся.
        hi = min(hi, min(param.max_for_trap(trap) for trap in targets))
    requested = param.get(scene.trap) + direction * step
    value = round(min(max(requested, lo), hi), config.PARAM_ROUND_DIGITS)
    for trap in targets:
        param.set(trap, value)
        trap.forecast.invalidate()
    if param.restarts:
        scene.new_round()               # новый начальный угол — сразу новая попытка
