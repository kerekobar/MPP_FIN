"""
Живые графики на панели справа от сцены:
    θ(t)  — угол, с пунктиром ±θ_крит: за ним зона прохода свободна;
    ω(t)  — угловая скорость;
    E(t)  — полная механическая энергия, пунктир — начальная E₀;
    ω(θ)  — фазовая траектория (при затухании — скручивающаяся спираль).

История хранит последние GRAPH_TIME_WINDOW секунд модельного времени.
Каждый участок кривой окрашен в цвет метода интегрирования, которым он посчитан.
"""

import math
from collections import deque

import pygame

import config

# Индексы величин в записи истории (t, θ°, ω, E, метод)
T, THETA, OMEGA, ENERGY, METHOD = range(5)


class History:
    def __init__(self) -> None:
        max_points = int(config.GRAPH_TIME_WINDOW / config.GRAPH_SAMPLE_INTERVAL) + 1
        self.samples: deque[tuple[float, float, float, float, int]] = deque(maxlen=max_points)
        self.next_sample_t = 0.0    # модельное время следующей точки, с

    def clear(self) -> None:
        self.samples.clear()
        self.next_sample_t = 0.0

    def record(self, t: float, theta: float, omega: float, energy: float,
               method_index: int) -> None:
        """
        Добавляет точку не чаще, чем раз в GRAPH_SAMPLE_INTERVAL.
        Шагов физики 200 в секунду, для графика столько не нужно.
        """
        if t >= self.next_sample_t:
            self.samples.append((t, math.degrees(theta), omega, energy, method_index))
            # Сетка точек фиксированная (0, 0.05, 0.10, …), чтобы интервал не «уползал»
            while self.next_sample_t <= t:
                self.next_sample_t += config.GRAPH_SAMPLE_INTERVAL


# ---------- Вспомогательное рисование ----------

def _dashed_h(screen, color, x0: int, x1: int, y: int) -> None:
    for x in range(x0, x1, 2 * config.GRAPH_DASH_PX):
        pygame.draw.line(screen, color, (x, y), (min(x + config.GRAPH_DASH_PX, x1 - 1), y))


def _dashed_v(screen, color, x: int, y0: int, y1: int) -> None:
    for y in range(y0, y1, 2 * config.GRAPH_DASH_PX):
        pygame.draw.line(screen, color, (x, y), (x, min(y + config.GRAPH_DASH_PX, y1 - 1)))


def _frame(screen, rect: pygame.Rect) -> None:
    pygame.draw.rect(screen, config.GRAPH_BG_COLOR, rect)
    pygame.draw.rect(screen, config.GRAPH_BORDER_COLOR, rect, 1)


def _value_to_y(rect: pygame.Rect, v: float, lo: float, hi: float) -> int:
    return round(rect.bottom - (v - lo) / (hi - lo) * rect.height)


def _curve(screen, points: list[tuple[int, int, int]]) -> None:
    """Ломаная; каждый отрезок — цветом метода его правой точки."""
    for (x1, y1, _), (x2, y2, m2) in zip(points, points[1:]):
        pygame.draw.line(screen, config.METHOD_COLORS[m2], (x1, y1), (x2, y2),
                         config.GRAPH_LINE_WIDTH_PX)


def _title(screen, font, rect: pygame.Rect, parts: list[tuple[str, tuple]]) -> None:
    """Заголовок из кусков разного цвета в левом верхнем углу графика."""
    x = rect.left + 4
    for text, color in parts:
        screen.blit(font.render(text, True, color), (x, rect.top + 3))
        x += font.size(text)[0]


# ---------- Графики ----------

def _time_plot(screen, font, rect, history: History, t_now: float, index: int,
               lo: float, hi: float, refs: list[float], ref_color, title) -> None:
    """График величины history[index] от времени; refs — уровни пунктирных линий."""
    _frame(screen, rect)
    if lo < 0.0 < hi:
        y0 = _value_to_y(rect, 0.0, lo, hi)
        pygame.draw.line(screen, config.GRAPH_ZERO_COLOR, (rect.left, y0), (rect.right - 1, y0))
    for ref in refs:
        _dashed_h(screen, ref_color, rect.left, rect.right, _value_to_y(rect, ref, lo, hi))

    points = []
    t_oldest = t_now - config.GRAPH_TIME_WINDOW
    for s in history.samples:
        if s[T] < t_oldest:
            continue                    # левее рамки — не рисуем
        x = rect.right - (t_now - s[T]) / config.GRAPH_TIME_WINDOW * rect.width
        points.append((round(x), _value_to_y(rect, s[index], lo, hi), s[METHOD]))
    _curve(screen, points)
    _title(screen, font, rect, title)


def _phase_plot(screen, font, rect, history: History, th_max: float, om_max: float,
                crit_deg: float | None) -> None:
    """Фазовая траектория: по горизонтали θ (°), по вертикали ω (рад/с)."""
    _frame(screen, rect)
    cx, cy = rect.centerx, rect.centery
    pygame.draw.line(screen, config.GRAPH_ZERO_COLOR, (rect.left, cy), (rect.right - 1, cy))
    pygame.draw.line(screen, config.GRAPH_ZERO_COLOR, (cx, rect.top), (cx, rect.bottom - 1))

    def to_px(th: float, om: float) -> tuple[int, int]:
        return (round(cx + th / th_max * rect.width / 2),
                round(cy - om / om_max * rect.height / 2))

    if crit_deg is not None and crit_deg < th_max:
        for sign in (-1, 1):
            x, _ = to_px(sign * crit_deg, 0.0)
            _dashed_v(screen, config.GRAPH_CRIT_COLOR, x, rect.top, rect.bottom)

    points = [(*to_px(s[THETA], s[OMEGA]), s[METHOD]) for s in history.samples]
    _curve(screen, points)
    if points:
        x, y, m = points[-1]
        pygame.draw.circle(screen, config.METHOD_COLORS[m], (x, y), config.GRAPH_POINT_RADIUS_PX)
    _title(screen, font, rect, [(f"ω(θ): фазовая траектория", config.TEXT_COLOR)])
    label = f"θ: ±{th_max:.0f}°  ω: ±{om_max:.1f} рад/с"
    screen.blit(font.render(label, True, config.HINT_COLOR),
                (rect.right - 4 - font.size(label)[0], rect.bottom - 3 - font.get_linesize()))


def draw_panel(screen: pygame.Surface, font: pygame.font.Font, history: History,
               t_now: float, e0: float, crit_angle: float | None,
               method_names: list[str]) -> None:
    """Вся панель графиков справа от сцены."""
    left = config.SCENE_WIDTH_PX
    pygame.draw.rect(screen, config.PANEL_BG_COLOR,
                     (left, 0, config.PANEL_WIDTH_PX, config.WINDOW_HEIGHT_PX))
    x = left + config.GRAPH_MARGIN_PX
    w = config.PANEL_WIDTH_PX - 2 * config.GRAPH_MARGIN_PX
    h = config.GRAPH_TIME_HEIGHT_PX
    step = h + config.GRAPH_GAP_PX
    y = config.GRAPH_MARGIN_PX
    rect_theta = pygame.Rect(x, y, w, h)
    rect_omega = pygame.Rect(x, y + step, w, h)
    rect_energy = pygame.Rect(x, y + 2 * step, w, h)
    rect_phase = pygame.Rect(x, y + 3 * step, w, config.GRAPH_PHASE_HEIGHT_PX)

    s = history.samples
    crit_deg = math.degrees(crit_angle) if crit_angle is not None else None
    headroom = config.GRAPH_HEADROOM

    # Шкалы подстраиваются под данные (симметрично для θ и ω)
    th_max = max([config.GRAPH_MIN_THETA_DEG] + [abs(p[THETA]) for p in s]) * headroom
    if crit_deg is not None:
        th_max = max(th_max, crit_deg * headroom)
    om_max = max([config.GRAPH_MIN_OMEGA] + [abs(p[OMEGA]) for p in s]) * headroom
    e_max = max([config.GRAPH_MIN_ENERGY, e0] + [p[ENERGY] for p in s]) * headroom

    crit_refs = [] if crit_deg is None else [crit_deg, -crit_deg]
    _time_plot(screen, font, rect_theta, history, t_now, THETA, -th_max, th_max,
               crit_refs, config.GRAPH_CRIT_COLOR,
               [(f"θ(t), °  ±{th_max:.0f}", config.TEXT_COLOR),
                ("  - - ±θ_крит" if crit_deg is not None else "", config.GRAPH_CRIT_COLOR)])
    _time_plot(screen, font, rect_omega, history, t_now, OMEGA, -om_max, om_max,
               [], None, [(f"ω(t), рад/с  ±{om_max:.1f}", config.TEXT_COLOR)])
    _time_plot(screen, font, rect_energy, history, t_now, ENERGY, 0.0, e_max,
               [e0], config.GRAPH_REF_COLOR,
               [(f"E(t), Дж  0…{e_max:.0f}", config.TEXT_COLOR),
                (f"  - - E₀ = {e0:.1f}", config.GRAPH_REF_COLOR)])
    label = f"последние {config.GRAPH_TIME_WINDOW:.0f} с"
    screen.blit(font.render(label, True, config.HINT_COLOR),
                (rect_energy.right - 4 - font.size(label)[0],
                 rect_energy.bottom - 3 - font.get_linesize()))
    _phase_plot(screen, font, rect_phase, history, th_max, om_max, crit_deg)

    # Легенда: цвет линии — метод интегрирования
    lx, ly = x, rect_phase.bottom + 4
    screen.blit(font.render("Метод:", True, config.HINT_COLOR), (lx, ly))
    lx += font.size("Метод: ")[0]
    short = ["явный", "полунеявн.", "RK4"]
    for i, name in enumerate(short[:len(method_names)]):
        text = f"{i + 1} {name}"
        screen.blit(font.render(text, True, config.METHOD_COLORS[i]), (lx, ly))
        lx += font.size(text)[0] + 8
