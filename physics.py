"""
Физическая модель: физический маятник «стержень + диск».

Тело вращается вокруг горизонтальной оси O. Угол θ отсчитывается от вертикали
вниз, против часовой стрелки — положительный.

Уравнение движения (основной закон динамики вращательного движения):
    I · θ'' = −M·g·d·sin θ − b·θ' + M₀·cos(Ω·t) − M·d·a_о(t)·cos θ
где
    I — момент инерции относительно оси подвеса, кг·м²
    M — полная масса, кг
    d — расстояние от оси до центра масс, м
    b — коэффициент сопротивления, Н·м·с
    M₀, Ω — амплитуда (Н·м) и круговая частота (рад/с) момента привода
    a_о(t) — горизонтальное ускорение оси, м/с²

Усложнения выключены по умолчанию (M₀ = 0, A_о = 0) — тогда уравнение исходное.

Движущаяся ось. Ось ездит по горизонтали по заданному закону
    x_о(t) = x₀ + A_о·sin(Ω_о·t),   a_о(t) = −A_о·Ω_о²·sin(Ω_о·t).
Движение оси задано (её двигает механизм, маятник на него не влияет).
Уравнение пишем в системе отсчёта, связанной с осью. Она движется с ускорением,
поэтому к каждой точке тела добавляется сила инерции −m·a_о (по горизонтали).
Суммарно это сила −M·a_о, приложенная в центре масс C = (d·sin θ, −d·cos θ).
Её момент относительно оси (z-компонента r × F):
    M_ин = x_C·F_y − y_C·F_x = d·sin θ·0 − (−d·cos θ)·(−M·a_о) = −M·d·a_о·cos θ.
Реакция оси приложена в самой оси и момента не даёт, а относительно оси тело
по-прежнему вращается с моментом инерции I — поэтому меняется только правая часть.
Проверка (experiment_pivot.py): при постоянном ускорении a маятник с трением
должен остановиться под углом θ = −arctan(a/g) — «эффективная гравитация» наклонена.
"""

import math
from dataclasses import dataclass

import config


@dataclass
class Pendulum:
    rod_mass: float = config.ROD_MASS
    rod_length: float = config.ROD_LENGTH
    disk_mass: float = config.DISK_MASS
    disk_radius: float = config.DISK_RADIUS
    damping: float = config.DAMPING
    g: float = config.G
    drive_torque: float = config.DRIVE_TORQUE
    drive_frequency: float = config.DRIVE_FREQUENCY
    pivot_x: float = 0.0                          # среднее положение оси по x, м
    pivot_y: float = 0.0                          # положение оси по y, м
    pivot_amplitude: float = config.PIVOT_AMPLITUDE      # A_о — размах движения оси, м
    pivot_frequency: float = config.PIVOT_FREQUENCY      # Ω_о — частота движения оси, рад/с

    # ---------- Характеристики тела ----------

    @property
    def mass(self) -> float:
        """Полная масса M = m_ст + m_д, кг."""
        return self.rod_mass + self.disk_mass

    @property
    def com_distance(self) -> float:
        """Расстояние от оси до центра масс d = (m_ст·L/2 + m_д·L) / M, м."""
        L = self.rod_length
        return (self.rod_mass * L / 2 + self.disk_mass * L) / self.mass

    @property
    def inertia(self) -> float:
        """
        Момент инерции относительно оси подвеса, кг·м².
          стержень относительно конца:          m_ст·L²/3
          диск относительно своего центра:      m_д·R²/2  (ось перпендикулярна диску)
          перенос диска на расстояние L (Штейнер): + m_д·L²
        """
        L, R = self.rod_length, self.disk_radius
        return (self.rod_mass * L**2 / 3
                + self.disk_mass * R**2 / 2
                + self.disk_mass * L**2)

    @property
    def natural_frequency(self) -> float:
        """Собственная круговая частота малых колебаний ω₀ = √(M·g·d / I), рад/с."""
        return math.sqrt(self.mass * self.g * self.com_distance / self.inertia)

    @property
    def small_angle_period(self) -> float:
        """Теоретический период малых колебаний T = 2π·√(I / (M·g·d)) = 2π/ω₀, с."""
        return 2 * math.pi / self.natural_frequency

    # ---------- Динамика ----------

    def drive(self, t: float) -> float:
        """Момент привода M₀·cos(Ω·t), Н·м."""
        return self.drive_torque * math.cos(self.drive_frequency * t)

    def pivot_acceleration(self, t: float) -> float:
        """Горизонтальное ускорение оси a_о = −A_о·Ω_о²·sin(Ω_о·t), м/с²."""
        w = self.pivot_frequency
        return -self.pivot_amplitude * w * w * math.sin(w * t)

    def inertial_torque(self, theta: float, t: float) -> float:
        """Момент силы инерции от ускорения оси −M·d·a_о·cos θ, Н·м (вывод — в начале файла)."""
        return -self.mass * self.com_distance * self.pivot_acceleration(t) * math.cos(theta)

    def angular_acceleration(self, theta: float, omega: float, t: float = 0.0) -> float:
        """
        θ'' = (−M·g·d·sin θ − b·ω + M₀·cos(Ω·t) − M·d·a_о(t)·cos θ) / I, рад/с².
        Время t нужно приводу и движению оси; без них от t ничего не зависит.
        """
        gravity_torque = -self.mass * self.g * self.com_distance * math.sin(theta)
        damping_torque = -self.damping * omega
        return (gravity_torque + damping_torque + self.drive(t)
                + self.inertial_torque(theta, t)) / self.inertia

    # ---------- Энергия ----------

    def kinetic_energy(self, omega: float) -> float:
        """Кинетическая энергия вращения ½·I·ω², Дж."""
        return 0.5 * self.inertia * omega**2

    def potential_energy(self, theta: float) -> float:
        """Потенциальная энергия M·g·d·(1 − cos θ), Дж (ноль в нижнем положении)."""
        return self.mass * self.g * self.com_distance * (1 - math.cos(theta))

    def total_energy(self, theta: float, omega: float) -> float:
        return self.kinetic_energy(omega) + self.potential_energy(theta)

    # ---------- Геометрия для отрисовки и столкновений ----------

    def blade_position(self, theta: float) -> tuple[float, float]:
        """Координаты центра диска относительно оси (x вправо, y вверх), м."""
        return (self.rod_length * math.sin(theta),
                -self.rod_length * math.cos(theta))

    # ---------- Положение оси в мире (для сцены) ----------

    def pivot_position(self, t: float = 0.0) -> tuple[float, float]:
        """Ось в мировых координатах: x₀ + A_о·sin(Ω_о·t), м."""
        return (self.pivot_x + self.pivot_amplitude * math.sin(self.pivot_frequency * t),
                self.pivot_y)

    def pivot_velocity(self, t: float = 0.0) -> float:
        """Горизонтальная скорость оси A_о·Ω_о·cos(Ω_о·t), м/с."""
        w = self.pivot_frequency
        return self.pivot_amplitude * w * math.cos(w * t)

    def blade_world(self, theta: float, t: float = 0.0) -> tuple[float, float]:
        """Центр диска в мировых координатах, м."""
        px, py = self.pivot_position(t)
        bx, by = self.blade_position(theta)
        return px + bx, py + by
