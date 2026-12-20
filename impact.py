"""
Удар маятника (диска или стержня) о кубик-игрок: мгновенный обмен импульсом.

Модель (классическая импульсная модель удара твёрдых тел):
  * удар длится бесконечно малое время, за это время меняются только скорости;
    сила тяжести, трение в оси и т. п. конечны и за удар ничего не успевают;
  * импульс J передаётся вдоль нормали контакта n (от кубика к маятнику):
    маятник получает +J·n, кубик −J·n (третий закон Ньютона);
  * трения между маятником и кубиком нет (касательного импульса нет);
  * кубик не вращается (только поступательное движение).

Маятник вращается вокруг неподвижной оси, поэтому импульс J·n, приложенный
в точке r (от оси), меняет его угловую скорость:
    I·Δω = (r × n)·J,       где r × n = r_x·n_y − r_y·n_x  (z-компонента)
Кубик массы m:
    m·Δv = −J·n

Скорость сближения вдоль нормали (отрицательна, если тела сближаются):
    u = (v_контакта − v_кубика)·n,   v_контакта = ω × r = (−ω·r_y, ω·r_x)
Коэффициент восстановления e задаёт скорость после удара: u' = −e·u.
Отсюда
    J = −(1 + e)·u / (1/m + (r × n)² / I) = −(1 + e)·u·m_эфф
и потеря кинетической энергии
    ΔK = −½·(1 − e²)·m_эфф·u²     (при e = 1 энергия сохраняется).

Пол. Если кубик стоит на полу, а импульс давит его вниз (диск сверху, n_y > 0),
пол не даёт кубику сдвинуться по вертикали — кубик «бесконечно тяжёлый» по y.
Тогда 1/m заменяется на n_x²/m, и вертикальная часть импульса уходит в пол.

Движущаяся ось. r отсчитывается от текущего положения оси, а скорость точки
диска — это скорость оси плюс ω × r. Движение оси задано механизмом и от удара
не меняется (ось «бесконечно тяжёлая»), поэтому формулы те же. Энергия считается
в системе отсчёта оси: за мгновение удара ось движется равномерно, и эта система
инерциальная.
"""

from dataclasses import dataclass

import config
from collision import Contact, circle_rect_contact, rod_rect_contact
from physics import Pendulum
from player import Player


@dataclass
class Impact:
    """Сведения об одном ударе — для текста на экране и для проверки."""
    impulse: float                # J, Н·с
    point: tuple[float, float]    # точка удара, м
    normal: tuple[float, float]   # нормаль от кубика к маятнику
    u_before: float               # скорость сближения до удара, м/с (< 0)
    u_after: float                # то же после удара, м/с (должно быть −e·u_before)
    ke_before: float              # кинетическая энергия системы до удара, Дж
    ke_after: float               # то же после удара, Дж
    m_eff: float                  # эффективная масса удара, кг
    floor_locked: bool            # кубик прижат к полу (вертикаль заблокирована)
    part: str                     # какая часть маятника коснулась кубика


def find_contact(pendulum: Pendulum, theta: float, player: Player,
                 t: float = 0.0) -> Contact | None:
    """Диск и стержень образуют одно тело. В месте их соединения нужен один импульс."""
    # Быстрое исключение далёких ловушек одинаково в прогнозе и в игре.
    reach = pendulum.rod_length + pendulum.disk_radius + pendulum.pivot_amplitude
    if abs(player.x - pendulum.pivot_x) > reach + player.half:
        return None
    ax, ay = pendulum.pivot_position(t)
    dx, dy = pendulum.blade_position(theta)
    cx, cy = ax + dx, ay + dy
    bounds = player.left, player.right, player.bottom, player.top
    disk = circle_rect_contact(cx, cy, pendulum.disk_radius, *bounds)
    rod = rod_rect_contact(ax, ay, cx, cy, config.ROD_WIDTH, *bounds)
    if rod is not None and (disk is None or rod.depth > disk.depth):
        return rod
    return disk


def lever(pendulum: Pendulum, contact: Contact, t: float) -> tuple[float, float]:
    """Вектор r от оси до точки контакта, м."""
    px, py = pendulum.pivot_position(t)
    return contact.point[0] - px, contact.point[1] - py


def kinetic_energy(pendulum: Pendulum, omega: float, player: Player, t: float = 0.0) -> float:
    """K = ½·I·ω² + ½·m·(v − v_оси)² — в системе отсчёта оси, Дж."""
    vx = player.vx - pendulum.pivot_velocity(t)
    return pendulum.kinetic_energy(omega) + 0.5 * config.PLAYER_MASS * (vx ** 2 + player.vy ** 2)


def normal_relative_speed(pendulum: Pendulum, omega: float, player: Player,
                          contact: Contact, t: float = 0.0) -> float:
    """u = (v_диска − v_кубика)·n в точке контакта, м/с; u < 0 — тела сближаются."""
    rx, ry = lever(pendulum, contact, t)
    nx, ny = contact.normal
    # Скорость точки контакта на маятнике равна скорости оси плюс ω × r.
    disk_vx = pendulum.pivot_velocity(t) - omega * ry
    disk_vy = omega * rx
    return (disk_vx - player.vx) * nx + (disk_vy - player.vy) * ny


def resolve_impact(pendulum: Pendulum, omega: float, player: Player,
                   contact: Contact, restitution: float,
                   t: float = 0.0) -> tuple[float, Impact | None]:
    """
    Применяет ударный импульс. Меняет скорость кубика на месте,
    возвращает новую ω маятника и сведения об ударе
    (None, если тела уже расходятся — тогда удара нет).
    """
    rx, ry = lever(pendulum, contact, t)
    nx, ny = contact.normal
    m, inertia = config.PLAYER_MASS, pendulum.inertia

    u = normal_relative_speed(pendulum, omega, player, contact, t)
    if u >= 0.0:
        return omega, None              # не сближаются — импульс не нужен

    floor_locked = player.on_ground and ny > 0.0
    inv_m_player = (nx * nx if floor_locked else 1.0) / m
    r_cross_n = rx * ny - ry * nx       # плечо импульса относительно оси, м
    m_eff = 1.0 / (inv_m_player + r_cross_n ** 2 / inertia)

    ke_before = kinetic_energy(pendulum, omega, player, t)
    impulse = -(1.0 + restitution) * u * m_eff

    omega_new = omega + impulse * r_cross_n / inertia
    player.vx -= impulse * nx / m
    if not floor_locked:
        player.vy -= impulse * ny / m

    return omega_new, Impact(
        impulse=impulse, point=contact.point, normal=contact.normal,
        u_before=u, u_after=normal_relative_speed(pendulum, omega_new, player, contact, t),
        ke_before=ke_before, ke_after=kinetic_energy(pendulum, omega_new, player, t),
        m_eff=m_eff, floor_locked=floor_locked, part=contact.part)


def push_out(player: Player, contact: Contact) -> None:
    """
    Раздвигает тела: сдвигает кубик на глубину проникновения против нормали.
    Без этого за шаг DT тела успевают слегка «войти» друг в друга, и перекрытие
    копилось бы. Сдвигаем только кубик — состояние маятника задаёт его уравнение.
    Если кубик прижат к полу, вниз его не толкаем.
    """
    nx, ny = contact.normal
    player.x -= nx * contact.depth
    if not (player.on_ground and ny > 0.0):
        player.y -= ny * contact.depth
