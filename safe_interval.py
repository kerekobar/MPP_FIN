"""
Геометрический интервал для зоны прохода.

Зона прохода — отрезок пола шириной W под (средним) положением оси x₀.
Она свободна от проекции диска, когда тот по горизонтали её не перекрывает.
Прогноз пути конкретного игрока с учётом высоты, скорости, прыжка и стержня
вычисляется отдельно в Scene.predict_run. Диск занимает
[x − R, x + R], где x — центр диска относительно x₀, поэтому «запас» до зоны
    m = |x| − R − W/2,       зона свободна  ⇔  m > 0.

Неподвижная ось: x = L·sin θ, и условие зависит только от угла —
|sin θ| > s_крит, s_крит = (W/2 + R) / L, то есть θ_крит < |θ| < π − θ_крит,
θ_крит = arcsin(s_крит). Если s_крит ≥ 1, безопасного положения нет.
Движущаяся ось: x = x_о(t) − x₀ + L·sin θ — запас зависит и от времени,
единого θ_крит нет, но интервалы по времени считаются так же.

По времени: безопасный интервал — промежуток [t₁, t₂], на котором m(t) > 0.
Границы находим по численной траектории, уточняя линейной интерполяцией.
Для нескольких маятников общее окно — пересечение их безопасных интервалов.

Прогноз в игре (ZoneForecast): «теневая» копия маятника считается тем же методом
и тем же шагом на FORECAST_HORIZON секунд вперёд. Пока маятник ничто не возмущает,
тень совпадает с настоящей траекторией бит в бит, поэтому прогноз и фактическое
положение препятствия не расходятся. Удар игрока или смена параметров меняют
траекторию — тогда прогноз пересчитывается.
"""

import math
from collections import deque
from dataclasses import dataclass

import config
from physics import Pendulum


def zone_margin(pendulum: Pendulum, theta: float, t: float = 0.0,
                width: float = config.PASS_ZONE_WIDTH) -> float:
    """Запас m = |x| − R − W/2, м: > 0 — диск не над зоной, ≤ 0 — над зоной."""
    x, _ = pendulum.blade_world(theta, t)
    return abs(x - pendulum.pivot_x) - pendulum.disk_radius - width / 2


def zone_blocked(pendulum: Pendulum, theta: float, t: float = 0.0,
                 width: float = config.PASS_ZONE_WIDTH) -> bool:
    """Диск над зоной прохода (касание тоже считается опасным)."""
    return zone_margin(pendulum, theta, t, width) <= 0.0


def critical_angle(pendulum: Pendulum, width: float = config.PASS_ZONE_WIDTH) -> float | None:
    """
    θ_крит = arcsin((W/2 + R) / L), рад. None — если безопасного угла нет
    или ось движется (тогда граница зависит ещё и от положения оси).
    """
    if pendulum.pivot_amplitude != 0.0:
        return None
    s = (width / 2 + pendulum.disk_radius) / pendulum.rod_length
    return math.asin(s) if s < 1.0 else None


def free_intervals(samples) -> list[tuple[float, float]]:
    """
    Интервалы, где запас m > 0, по последовательности (t, m).
    Границы уточняются линейной интерполяцией нуля m между соседними точками.
    Интервал, начатый до первой или не закончившийся к последней точке,
    обрезается этими точками.
    """
    intervals = []
    start = None
    prev_t = prev_m = None
    for t, m in samples:
        if prev_t is None:
            if m > 0.0:
                start = t
        elif (prev_m > 0.0) != (m > 0.0):
            t_cross = prev_t + (t - prev_t) * prev_m / (prev_m - m)   # m = 0 на прямой
            if m > 0.0:
                start = t_cross
            else:
                intervals.append((start, t_cross))
                start = None
        prev_t, prev_m = t, m
    if start is not None:
        intervals.append((start, prev_t))
    return intervals


def intersect_intervals(lists: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Пересечение наборов интервалов: моменты, когда свободны все зоны сразу."""
    result = lists[0]
    for other in lists[1:]:
        merged, i, j = [], 0, 0
        while i < len(result) and j < len(other):
            a = max(result[i][0], other[j][0])
            b = min(result[i][1], other[j][1])
            if a < b:
                merged.append((a, b))
            # Сдвигаем тот интервал, который заканчивается раньше
            if result[i][1] < other[j][1]:
                i += 1
            else:
                j += 1
        result = merged
    return result


@dataclass
class ZoneStatus:
    """Состояние зоны (или всех зон) для подсказки игроку."""
    free_now: bool               # свободна ли сейчас
    change_in: float | None      # через сколько секунд состояние сменится (None — не в горизонте)
    window: float | None         # если сейчас занято: длительность ближайшего окна, с
    window_cut: bool = False     # окно упирается в конец горизонта — длится не меньше window


def status_from_intervals(intervals: list[tuple[float, float]], t_now: float,
                          horizon_end: float, free_now: bool) -> ZoneStatus:
    """
    Свободно сейчас — через сколько закроется; занято — через сколько откроется
    ближайшее окно и сколько оно продлится.
    """
    for start, end in intervals:
        cut = end >= horizon_end
        if free_now and start <= t_now:
            return ZoneStatus(True, None if cut else end - t_now, None)
        if not free_now and start > t_now:
            return ZoneStatus(False, start - t_now, end - start, cut)
    return ZoneStatus(free_now, None, None)


class ZoneForecast:
    """Прогноз безопасных интервалов на FORECAST_HORIZON секунд вперёд (см. описание модуля)."""

    def __init__(self, width: float = config.PASS_ZONE_WIDTH) -> None:
        self.width = width      # ширина зоны прохода, м
        self.samples: deque[tuple[float, float, float, float]] = deque()   # (t, θ, ω, m)
        self.dirty = True       # прогноз устарел и будет пересчитан при следующем запросе
        self._source = None     # (маятник, метод) — для продления прогноза

    def invalidate(self) -> None:
        """Траекторию возмутили (удар, смена параметров или метода) — пересчитать."""
        self.dirty = True

    def rebuild(self, pendulum: Pendulum, method, theta: float, omega: float, t: float) -> None:
        """Пересчёт с текущего состояния: тень идёт тем же методом и шагом DT, что и игра."""
        self._source = (pendulum, method)
        self.samples.clear()
        self.samples.append((t, theta, omega, zone_margin(pendulum, theta, t, self.width)))
        for _ in range(int(round(config.FORECAST_HORIZON / config.DT))):
            self._extend()
        self.dirty = False

    def _extend(self) -> None:
        """Ещё один шаг тени в конец прогноза."""
        pendulum, method = self._source
        t, theta, omega, _ = self.samples[-1]
        theta, omega = method(theta, omega, pendulum.angular_acceleration, config.DT, t)
        t += config.DT
        self.samples.append((t, theta, omega, zone_margin(pendulum, theta, t, self.width)))

    def advance(self, theta: float, omega: float) -> None:
        """
        Вызывается после каждого настоящего шага. Если настоящее состояние совпадает
        с прогнозом, сдвигаем окно прогноза на шаг; если нет — траекторию что-то
        возмутило, прогноз помечается устаревшим.
        """
        if self.dirty or len(self.samples) < 2:
            self.dirty = True
            return
        _, p_theta, p_omega, _ = self.samples[1]
        if p_theta != theta or p_omega != omega:
            self.dirty = True
            return
        self.samples.popleft()
        self._extend()

    @property
    def free_now(self) -> bool:
        return self.samples[0][3] > 0.0

    @property
    def t_now(self) -> float:
        return self.samples[0][0]

    @property
    def horizon_end(self) -> float:
        return self.samples[-1][0]

    def intervals(self) -> list[tuple[float, float]]:
        """Безопасные интервалы в пределах горизонта, абсолютное модельное время, с."""
        return free_intervals((t, m) for t, _, _, m in self.samples)

    def status(self) -> ZoneStatus:
        return status_from_intervals(self.intervals(), self.t_now, self.horizon_end,
                                     self.free_now)
