"""
Игрок — кубик со стороной PLAYER_SIZE.

Координаты в метрах в той же системе, что и маятник:
начало — ось подвеса, x вправо, y вверх. Пол на y = −FLOOR_DEPTH.
Положение кубика задаётся его центром (x, y).

Движение по каждой оси интегрируется тем же полунеявным методом Эйлера,
что и маятник: функция из integrators.py работает с любой парой
«координата — скорость», если передать ей нужное ускорение.
"""

import math

import config
from integrators import semi_implicit_euler


class Player:
    def __init__(self, start_x: float = config.PLAYER_START_X,
                 level_half_width: float = config.LEVEL_HALF_WIDTH) -> None:
        self.half = config.PLAYER_SIZE / 2        # половина стороны, м
        self.jump_speed = math.sqrt(2 * config.G * config.PLAYER_JUMP_HEIGHT)  # м/с
        self.start_x = start_x                    # точка старта, м
        self.level_half_width = level_half_width  # стены уровня на ±этом x, м
        self.reset()

    def reset(self) -> None:
        """Начальное положение: стоит на полу в точке старта."""
        self.x = self.start_x
        self.y = -config.FLOOR_DEPTH + self.half
        self.vx = 0.0                             # м/с
        self.vy = 0.0                             # м/с
        self.on_ground = True

    # ---------- Границы (для отрисовки и будущих столкновений) ----------

    @property
    def left(self) -> float:
        return self.x - self.half

    @property
    def right(self) -> float:
        return self.x + self.half

    @property
    def bottom(self) -> float:
        return self.y - self.half

    @property
    def top(self) -> float:
        return self.y + self.half

    # ---------- Управление ----------

    def jump(self) -> None:
        """Прыжок только с пола: вертикальная скорость v = √(2·g·h)."""
        if self.on_ground:
            self.vy = self.jump_speed
            self.on_ground = False

    # ---------- Физика ----------

    def step(self, move_dir: int, dt: float) -> None:
        """
        Один шаг dt.
        move_dir: −1 — влево, 0 — стоять, +1 — вправо.
        """
        # Горизонталь: стремимся к скорости move_dir·v_ходьбы, но ускорение ограничено
        # (сила, которую ноги могут передать через трение о пол). Без ввода кубик
        # тормозит с тем же ограниченным ускорением, а не останавливается мгновенно.
        target_vx = move_dir * config.PLAYER_WALK_SPEED
        a_max = config.PLAYER_GROUND_ACCEL if self.on_ground else config.PLAYER_AIR_ACCEL

        def accel_x(_x: float, vx: float, _t: float) -> float:
            needed = (target_vx - vx) / dt          # ускорение, чтобы достичь цели за шаг
            return max(-a_max, min(a_max, needed))

        def accel_y(_y: float, _vy: float, _t: float) -> float:
            return -config.G                        # только сила тяжести

        self.x, self.vx = semi_implicit_euler(self.x, self.vx, accel_x, dt)
        self.y, self.vy = semi_implicit_euler(self.y, self.vy, accel_y, dt)

        # Пол: не даём провалиться, вертикальная скорость гасится (неупругий контакт)
        floor_y = -config.FLOOR_DEPTH + self.half
        if self.y <= floor_y:
            self.y = floor_y
            self.vy = 0.0
            self.on_ground = True
        else:
            self.on_ground = False

        # Стены уровня — края сцены
        wall = self.level_half_width - self.half
        if abs(self.x) > wall:
            self.x = math.copysign(wall, self.x)
            self.vx = 0.0
