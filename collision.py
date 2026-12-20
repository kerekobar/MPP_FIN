"""
Столкновения диска и стержня маятника с прямоугольником (кубик-игрок).

Чистая геометрия, без pygame: на вход — метры, на выход — описание контакта.
Прямоугольник выровнен по осям (AABB): кубик не вращается.

Идея: ближайшая к центру круга точка прямоугольника получается «зажатием»
координат центра в границы прямоугольника. Если расстояние от центра до этой
точки меньше радиуса — круг и прямоугольник пересекаются.

Это точнее, чем сравнивать описанные квадраты: у угла кубика описанный
квадрат диска уже перекрывается с кубиком, а сам диск ещё нет.
"""

import math
from dataclasses import dataclass

import config


@dataclass
class Contact:
    point: tuple[float, float]    # точка контакта на поверхности кубика, м
    normal: tuple[float, float]   # единичная нормаль от кубика к препятствию
    depth: float                  # глубина взаимного проникновения, м (> 0)
    part: str = "диск"


def circle_rect_contact(cx: float, cy: float, r: float,
                        left: float, right: float,
                        bottom: float, top: float) -> Contact | None:
    """
    Контакт круга (центр cx, cy; радиус r) с прямоугольником [left, right] × [bottom, top].
    Возвращает None, если пересечения нет. Касание без проникновения (depth = 0)
    не считается контактом.
    """
    # Ближайшая к центру круга точка прямоугольника
    px = min(max(cx, left), right)
    py = min(max(cy, bottom), top)
    dx, dy = cx - px, cy - py
    dist2 = dx * dx + dy * dy

    if dist2 >= r * r:
        return None

    if dist2 > 0.0:
        # Обычный случай: центр круга снаружи прямоугольника
        dist = math.sqrt(dist2)
        return Contact(point=(px, py), normal=(dx / dist, dy / dist), depth=r - dist)

    # Редкий случай: центр круга внутри прямоугольника (глубокое проникновение).
    # Выталкиваем через ближайшую сторону — по ней путь наружу короче всего.
    to_side = {
        (-1.0, 0.0): cx - left,
        (1.0, 0.0): right - cx,
        (0.0, -1.0): cy - bottom,
        (0.0, 1.0): top - cy,
    }
    normal, d = min(to_side.items(), key=lambda item: item[1])
    point = (cx + normal[0] * d, cy + normal[1] * d)
    return Contact(point=point, normal=normal, depth=r + d)


def rod_rect_contact(ax: float, ay: float, bx: float, by: float, width: float,
                     left: float, right: float, bottom: float, top: float) -> Contact | None:
    """Стержень — прямоугольник шириной width вдоль отрезка AB.

    По теореме о разделяющей оси (SAT) достаточно проверить проекции на
    нормали к сторонам обоих прямоугольников. Ось наименьшего перекрытия
    даёт нормаль контакта и глубину, на которую нужно раздвинуть тела.
    """
    half = width / 2
    if (max(ax, bx) + half <= left or min(ax, bx) - half >= right
            or max(ay, by) + half <= bottom or min(ay, by) - half >= top):
        return None

    length = math.hypot(bx - ax, by - ay)
    if not length or width <= 0:
        return None
    ux, uy = (bx - ax) / length, (by - ay) / length
    vx, vy = -uy, ux
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    px, py = (left + right) / 2, (bottom + top) / 2
    hx, hy = (right - left) / 2, (top - bottom) / 2
    depth = math.inf
    for x, y in ((1., 0.), (0., 1.), (ux, uy), (vx, vy)):
        rod = length / 2 * abs(ux*x + uy*y) + half * abs(vx*x + vy*y)
        box = hx * abs(x) + hy * abs(y)
        distance = (cx - px)*x + (cy - py)*y
        overlap = rod + box - abs(distance)
        if overlap <= 0:
            return None
        if overlap < depth:
            depth = overlap
            nx, ny = (x, y) if distance >= 0 else (-x, -y)

    # Точка приложения импульса на кубике. При контакте углом это вершина.
    # Если соприкасаются две грани, берём середину общей части вдоль касательной.
    def face_span(x, y, axes, sign):
        mid, radius = -ny*x + nx*y, 0.0
        for dx, dy, extent in axes:
            projection = nx*dx + ny*dy
            if abs(projection) < config.SAT_PROJECTION_TOL:
                radius += extent
            else:
                mid += sign * math.copysign(extent, projection) * (-ny*dx + nx*dy)
        return mid - radius, mid + radius

    lo1, hi1 = face_span(px, py, ((1, 0, hx), (0, 1, hy)), 1)
    lo2, hi2 = face_span(cx, cy, ((ux, uy, length / 2), (vx, vy, half)), -1)
    tangent = (max(lo1, lo2) + min(hi1, hi2)) / 2
    normal = nx*px + ny*py + hx*abs(nx) + hy*abs(ny)
    point = (normal*nx - tangent*ny, normal*ny + tangent*nx)
    return Contact(point, (nx, ny), depth, part="стержень")
