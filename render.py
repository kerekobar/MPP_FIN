"""
Отрисовка сцены: пол и зоны, маятники, кубик, прогноз зон, текст и строка параметров.
Состояние берётся из scene.py, графики справа рисует graphs.py.

Перевод координат: физика в метрах (x вправо, y вверх, пол на y = −FLOOR_DEPTH),
экран в пикселях (начало в левом верхнем углу, y вниз). Пол всегда на одной
высоте экрана FLOOR_Y_PX, x = 0 — центр сцены; масштаб у каждого уровня свой.
"""

import math

import pygame

import config
from impact import Impact
from physics import Pendulum
from player import Player
from safe_interval import zone_blocked
from scene import CAUGHT, METHOD_LIST, MULTI, PARAMS, PASSED, Scene, Trap


class View:
    """Масштаб уровня и перевод метров в пиксели."""

    def __init__(self, pixels_per_meter: float) -> None:
        self.ppm = pixels_per_meter

    @classmethod
    def for_scene(cls, scene: Scene) -> "View":
        # При больших |θ₀| диск поднимается выше оси. Оставляем место под текст
        # на обоих концах размаха, не меняя масштаб в ходе свободного качания.
        scale = scene.level.pixels_per_meter
        top = config.TEXT_MARGIN_PX + config.HUD_CLEAR_ROWS * config.LINE_HEIGHT_PX
        for trap in scene.traps:
            p = trap.pendulum
            height = trap.pivot_height + p.disk_radius - p.rod_length * math.cos(trap.theta0)
            scale = min(scale, (config.FLOOR_Y_PX - top) / height)
        return cls(scale)

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Точка из метров в пиксели; знак y меняется, т. к. на экране y вниз."""
        px = config.SCENE_WIDTH_PX / 2 + x * self.ppm
        py = config.FLOOR_Y_PX - (y + config.FLOOR_DEPTH) * self.ppm
        return round(px), round(py)

    def length(self, meters: float) -> int:
        return round(meters * self.ppm)


# ---------- Мир ----------

def draw_floor(screen: pygame.Surface, view: View, scene: Scene) -> None:
    """Пол, зоны прохода (красная — диск над зоной, зелёная — нет) и финиш."""
    floor_y = config.FLOOR_Y_PX
    pygame.draw.rect(screen, config.FLOOR_COLOR,
                     (0, floor_y, config.SCENE_WIDTH_PX, config.WINDOW_HEIGHT_PX - floor_y))
    for trap in scene.traps:
        p = trap.pendulum
        left, _ = view.to_screen(p.pivot_x - trap.zone_width / 2, -config.FLOOR_DEPTH)
        right, _ = view.to_screen(p.pivot_x + trap.zone_width / 2, -config.FLOOR_DEPTH)
        blocked = zone_blocked(p, trap.theta, scene.t, trap.zone_width)
        color = config.ZONE_BLOCKED_COLOR if blocked else config.ZONE_FREE_COLOR
        pygame.draw.rect(screen, color, (left, floor_y, right - left, config.ZONE_THICKNESS_PX))

    finish_left, _ = view.to_screen(scene.level.finish_x, -config.FLOOR_DEPTH)
    pygame.draw.rect(screen, config.FINISH_COLOR,
                     (finish_left, floor_y, config.SCENE_WIDTH_PX - finish_left,
                      config.ZONE_THICKNESS_PX))


def draw_pendulum(screen: pygame.Surface, view: View, pendulum: Pendulum, theta: float,
                  t: float, selected: bool) -> None:
    """Направляющая оси (если ось ездит), стержень, диск в реальном масштабе и ось."""
    if pendulum.pivot_amplitude > 0.0:
        a = pendulum.pivot_amplitude
        left = view.to_screen(pendulum.pivot_x - a, pendulum.pivot_y)
        right = view.to_screen(pendulum.pivot_x + a, pendulum.pivot_y)
        pygame.draw.line(screen, config.PIVOT_RAIL_COLOR, left, right, 3)
    ax, ay = pendulum.pivot_position(t)
    bx, by = pendulum.blade_world(theta, t)
    pivot, blade = view.to_screen(ax, ay), view.to_screen(bx, by)
    # Те же четыре вершины, что у прямоугольника для проверки контакта.
    dx = config.ROD_WIDTH / 2 * math.cos(theta)
    dy = config.ROD_WIDTH / 2 * math.sin(theta)
    pygame.draw.polygon(screen, config.ROD_COLOR, [
        view.to_screen(ax + dx, ay + dy), view.to_screen(bx + dx, by + dy),
        view.to_screen(bx - dx, by - dy), view.to_screen(ax - dx, ay - dy)])
    pygame.draw.circle(screen, config.DISK_COLOR, blade, view.length(pendulum.disk_radius))
    pivot_color = config.PARAM_SELECTED_COLOR if selected else config.PIVOT_COLOR
    pygame.draw.circle(screen, pivot_color, pivot, config.PIVOT_RADIUS_PX)


def draw_player(screen: pygame.Surface, view: View, player: Player, hit: bool) -> None:
    """Кубик: левый верхний угол в метрах → пиксели, сторона в масштабе."""
    left, top = view.to_screen(player.left, player.top)
    size_px = view.length(config.PLAYER_SIZE)
    rect = (left, top, size_px, size_px)
    pygame.draw.rect(screen, config.PLAYER_HIT_COLOR if hit else config.PLAYER_COLOR, rect)
    pygame.draw.rect(screen, config.PLAYER_BORDER_COLOR, rect, config.PLAYER_BORDER_PX)


def draw_impact(screen: pygame.Surface, view: View, impact: Impact) -> None:
    """Точка удара и нормаль (от кубика к маятнику) — вдоль неё передан импульс."""
    px, py = impact.point
    nx, ny = impact.normal
    start = view.to_screen(px, py)
    end = view.to_screen(px + nx * config.CONTACT_NORMAL_LENGTH,
                         py + ny * config.CONTACT_NORMAL_LENGTH)
    pygame.draw.line(screen, config.CONTACT_COLOR, start, end, 2)
    pygame.draw.circle(screen, config.CONTACT_COLOR, start, config.CONTACT_POINT_RADIUS_PX)


# ---------- Прогноз зон ----------

def _intervals_bar(screen: pygame.Surface, intervals, t_now: float,
                   x0: int, x1: int, y: int, h: int) -> None:
    """Полоса времени: красный фон, зелёные — безопасные интервалы."""
    pygame.draw.rect(screen, config.ZONE_BLOCKED_COLOR, (x0, y, x1 - x0, h))
    scale = (x1 - x0) / config.FORECAST_HORIZON          # пикселей на секунду
    for start, end in intervals:
        a = x0 + (start - t_now) * scale
        b = x0 + (end - t_now) * scale
        pygame.draw.rect(screen, config.ZONE_FREE_COLOR, (round(a), y, max(1, round(b - a)), h))


def draw_forecast_bar(screen: pygame.Surface, font: pygame.font.Font, scene: Scene) -> None:
    """
    Полоса прогноза на FORECAST_HORIZON секунд: левый край — «сейчас»,
    зелёные участки — безопасные интервалы, риски — каждую секунду.
    В уровне с тремя маятниками толстая полоса — общее окно (свободны все зоны),
    под ней тонкие — каждый маятник отдельно.
    """
    y, h = config.FORECAST_BAR_Y_PX, config.FORECAST_BAR_HEIGHT_PX
    x0 = config.FORECAST_BAR_LEFT_PX
    x1 = config.SCENE_WIDTH_PX - config.TEXT_MARGIN_PX
    subject = "Все зоны" if len(scene.traps) > 1 else "Диск и зона"
    label = f"{subject}, {config.FORECAST_HORIZON:.0f} с"
    screen.blit(font.render(label, True, config.TEXT_COLOR),
                (config.TEXT_MARGIN_PX, y + (h - font.get_linesize()) // 2))

    t_now = scene.t
    _intervals_bar(screen, scene.common_intervals(), t_now, x0, x1, y, h)
    scale = (x1 - x0) / config.FORECAST_HORIZON
    for k in range(1, int(config.FORECAST_HORIZON)):
        x = round(x0 + k * scale)
        pygame.draw.line(screen, config.FORECAST_TICK_COLOR, (x, y), (x, y + h - 1))

    if len(scene.traps) > 1:
        th = config.FORECAST_TRAP_BAR_PX
        order = ", ".join(str(i + 1) for i in range(len(scene.traps)))
        screen.blit(font.render(f"Сверху вниз — {order}", True, config.TEXT_COLOR),
                    (config.TEXT_MARGIN_PX, y + h + 2))
        for i, trap in enumerate(scene.traps):
            ty = y + h + 2 + i * (th + 2)
            _intervals_bar(screen, trap.forecast.intervals(), t_now, x0, x1, ty, th)


# ---------- Текст ----------

def zone_status_line(scene: Scene) -> tuple[str, tuple[int, int, int]]:
    """Строка о безопасном интервале: сколько ещё свободно или когда откроется окно."""
    st = scene.zone_status()
    horizon = config.FORECAST_HORIZON
    if len(scene.traps) > 1:
        free, busy = "Все диски вне зон", "Есть диск над зоной"
    else:
        free, busy = "Диск вне зоны", "Диск над зоной"
    if st.free_now:
        if st.change_in is None:
            return f"{free} (дольше {horizon:.0f} с)", config.ZONE_FREE_COLOR
        return f"{free} ещё {st.change_in:.2f} с", config.ZONE_FREE_COLOR
    if st.change_in is None:
        return f"{busy}: окон в ближайшие {horizon:.0f} с нет", config.ZONE_BLOCKED_COLOR
    at_least = "≥ " if st.window_cut else ""
    return (f"{busy}: окно через {st.change_in:.2f} с на {at_least}{st.window:.2f} с",
            config.ZONE_BLOCKED_COLOR)


def draw_hud(screen: pygame.Surface, font: pygame.font.Font, scene: Scene, paused: bool) -> None:
    """Текст слева сверху: метод, t, состояние выбранного маятника, интервал, счёт, удар."""
    trap: Trap = scene.trap
    p, theta, omega = trap.pendulum, trap.theta, trap.omega
    lines = [
        (f"Метод: {METHOD_LIST[scene.method_index][0]}", config.METHOD_COLORS[scene.method_index]),
        (f"t = {scene.t:6.2f} с", config.TEXT_COLOR),
    ]
    if len(scene.traps) > 1:
        lines.append((f"Маятник {scene.selected + 1} из {len(scene.traps)} (Tab — другой)",
                      config.PARAM_SELECTED_COLOR))
    lines += [
        (f"θ = {math.degrees(theta):7.2f}°   ω = {omega:+6.3f} рад/с", config.TEXT_COLOR),
        (f"E = {p.total_energy(theta, omega):7.2f} Дж   T₀ = {p.small_angle_period:.2f} с",
         config.TEXT_COLOR),
        zone_status_line(scene),
        (f"Пройдено: {scene.passed}   Попался: {scene.caught}", config.FINISH_COLOR),
    ]
    imp = scene.last_impact
    if imp:
        dk = imp.ke_after - imp.ke_before
        lines.append((f"{imp.part.capitalize()}  J = {imp.impulse:.2f} Н·с  ΔK = {dk:+.2f} Дж",
                      config.PLAYER_HIT_COLOR if scene.flash else config.TEXT_COLOR))
    if paused:
        lines.append(("ПАУЗА", config.PIVOT_COLOR))

    y = config.TEXT_MARGIN_PX
    for text, color in lines:
        screen.blit(font.render(text, True, color), (config.TEXT_MARGIN_PX, y))
        y += config.LINE_HEIGHT_PX


def draw_params(screen: pygame.Surface, font: pygame.font.Font, scene: Scene,
                selected: int) -> None:
    """Строки параметров выбранного маятника; выбранный параметр отмечен «>»."""
    col_w = (config.SCENE_WIDTH_PX - 2 * config.TEXT_MARGIN_PX) // config.PARAM_COLUMNS
    for i, prm in enumerate(PARAMS):
        row, col = divmod(i, config.PARAM_COLUMNS)
        mark = ">" if i == selected else " "
        sep = "" if prm.unit == "°" else " "      # «60°», но «2.00 м»
        value = f"{prm.get(scene.trap):.{prm.digits}f}{sep}{prm.unit}"
        if prm.shared and len(scene.traps) > 1:
            text = f"{mark}{prm.label}={value} (все)"
        else:
            text = f"{mark}{prm.label} = {value}"
        color = config.PARAM_SELECTED_COLOR if i == selected else config.TEXT_COLOR
        screen.blit(font.render(text, True, color),
                    (config.TEXT_MARGIN_PX + col * col_w,
                     config.PARAM_ROW_Y_PX + row * config.PARAM_ROW_HEIGHT_PX))

    level = "один" if scene.mode == MULTI else "три"
    hint = (f"A/D, W — игрок  Пробел — пауза  R — сброс  ↑↓ ←→ — параметры  "
            f"1/2/3 — метод  M — {level} маятн.")
    if len(scene.traps) > 1:
        hint += "  Tab"
    screen.blit(font.render(hint, True, config.HINT_COLOR),
                (config.TEXT_MARGIN_PX,
                 config.WINDOW_HEIGHT_PX - config.TEXT_MARGIN_PX - font.get_linesize()))


def draw_run_predictions(screen: pygame.Surface, font: pygame.font.Font, scene: Scene) -> None:
    """Два варианта действий сейчас. В воздухе второй прыжок недоступен."""
    if scene.outcome is not None:
        return
    rows = math.ceil(len(PARAMS) / config.PARAM_COLUMNS)
    y = config.PARAM_ROW_Y_PX + rows * config.PARAM_ROW_HEIGHT_PX
    for jump, label in ((False, "Удерживать D"), (True, "Прыжок и D")):
        if jump and not scene.player.on_ground:
            continue
        prediction = scene.predict_run(jump)
        if prediction.outcome == PASSED:
            text = f"финиш через {prediction.elapsed:.2f} с"
            color = config.ZONE_FREE_COLOR
        elif prediction.outcome == CAUGHT:
            number = f" №{prediction.trap_number}" if scene.mode == MULTI else ""
            text = f"контакт ({prediction.part}{number}) через {prediction.elapsed:.2f} с"
            color = config.PLAYER_HIT_COLOR
        else:
            text = f"финиш за пределами {prediction.elapsed:.0f} с"
            color = config.HINT_COLOR
        x = config.TEXT_MARGIN_PX + (config.SCENE_WIDTH_PX // 2 if jump else 0)
        screen.blit(font.render(f"{label}: {text}", True, color), (x, y))


def draw_banner(screen: pygame.Surface, font: pygame.font.Font, outcome: str) -> None:
    """Верхний правый угол оставляет видимыми кубик и нормаль удара."""
    if outcome == CAUGHT:
        text, color = "ПОПАЛСЯ!", config.PLAYER_HIT_COLOR
    else:
        text, color = "ПРОЙДЕНО!", config.FINISH_COLOR
    surf = font.render(text, True, color)
    margin = config.TEXT_MARGIN_PX
    screen.blit(surf, surf.get_rect(topright=(config.SCENE_WIDTH_PX - margin, margin)))


def draw_scene(screen: pygame.Surface, fonts: dict, scene: Scene, selected_param: int,
               paused: bool) -> None:
    """Вся левая часть окна (сцена). Панель графиков рисуется отдельно."""
    view = View.for_scene(scene)
    draw_floor(screen, view, scene)
    draw_forecast_bar(screen, fonts["small"], scene)
    draw_params(screen, fonts["param"], scene, selected_param)
    draw_run_predictions(screen, fonts["param"], scene)
    for i, trap in enumerate(scene.traps):
        draw_pendulum(screen, view, trap.pendulum, trap.theta, scene.t,
                      selected=len(scene.traps) > 1 and i == scene.selected)
    draw_player(screen, view, scene.player, hit=scene.flash)
    if scene.flash:
        draw_impact(screen, view, scene.last_impact)
    draw_hud(screen, fonts["main"], scene, paused)
    if scene.outcome:
        draw_banner(screen, fonts["banner"], scene.outcome)
