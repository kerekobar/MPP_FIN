"""
Маятник-ловушка в реальном времени (pygame на SDL2): главный цикл и управление.

Физика — physics.py, integrators.py, player.py, collision.py, impact.py;
безопасный интервал — safe_interval.py; уровни и правила — scene.py;
отрисовка — render.py; графики — graphs.py.

Цель: провести кубик слева направо до финиша, не задев диск или стержень.
Задел — попытка проиграна, дошёл — пройдена; затем новая попытка.

Управление:
    A / D     — игрок: влево / вправо
    W         — игрок: прыжок
    пробел    — пауза / продолжить
    R         — сброс: счёт обнуляется, новая попытка (параметры сохраняются)
    ↑ / ↓     — выбрать параметр маятника (строки параметров внизу)
    ← / →     — уменьшить / увеличить выбранный параметр
    1 / 2 / 3 — метод интегрирования: явный Эйлер / полунеявный Эйлер / RK4
                (переключение без перезапуска: продолжаем с текущего θ, ω)
    M         — уровень: один маятник / три маятника
    Tab       — выбрать маятник для графиков и индивидуальных настроек
                (амплитуда A_о и частота Ω_о общие для всех трёх подвесов)
    Esc       — выход

Запуск:  python main.py
"""

import pygame

import config
from graphs import draw_panel
from render import draw_scene
from safe_interval import critical_angle
from scene import METHOD_LIST, PARAMS, Scene, change_param

METHOD_KEYS = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2,
               pygame.K_KP1: 0, pygame.K_KP2: 1, pygame.K_KP3: 2}


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((config.WINDOW_WIDTH_PX, config.WINDOW_HEIGHT_PX))
    pygame.display.set_caption("Маятник-ловушка")
    pygame.key.set_repeat(config.KEY_REPEAT_DELAY_MS, config.KEY_REPEAT_INTERVAL_MS)
    fonts = {
        "main": pygame.font.SysFont(config.FONT_NAME, config.FONT_SIZE_PX),
        "small": pygame.font.SysFont(config.FONT_NAME, config.GRAPH_FONT_SIZE_PX),
        "param": pygame.font.SysFont(config.FONT_NAME, config.PARAM_FONT_SIZE_PX),
        "banner": pygame.font.SysFont(config.FONT_NAME, config.BANNER_FONT_SIZE_PX, bold=True),
    }
    clock = pygame.time.Clock()

    scene = Scene()
    method_names = [name for name, _ in METHOD_LIST]
    selected = 0            # номер выбранного параметра в PARAMS
    paused = False

    # Накопитель реального времени, ещё не просчитанного физикой, с.
    # Физика всегда идёт фиксированным шагом DT (как в experiments.py),
    # а за кадр делается столько шагов, сколько «набежало» реального времени.
    accumulator = 0.0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    scene.reset_all()
                    accumulator = 0.0
                elif event.key == pygame.K_m:
                    scene.toggle_mode()
                    accumulator = 0.0
                elif event.key == pygame.K_TAB:
                    scene.select_next()
                elif event.key == pygame.K_w:
                    if not paused:          # на паузе прыжок не «копится»
                        scene.jump()
                elif event.key in METHOD_KEYS:
                    scene.set_method(METHOD_KEYS[event.key])
                elif event.key == pygame.K_UP:
                    selected = (selected - 1) % len(PARAMS)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(PARAMS)
                elif event.key == pygame.K_LEFT:
                    change_param(scene, PARAMS[selected], -1)
                elif event.key == pygame.K_RIGHT:
                    change_param(scene, PARAMS[selected], +1)

        # Реальное время кадра, с; обрезаем, чтобы после зависания не считать тысячи шагов.
        # tick вызываем и на паузе — он держит частоту кадров.
        frame_time = min(clock.tick(config.FPS) / 1000.0, config.MAX_FRAME_TIME)

        # На паузе время в накопитель не идёт: после паузы маятник не «догоняет» рывком
        if not paused:
            accumulator += frame_time

        # Направление ходьбы по зажатым клавишам: −1, 0 или +1
        keys = pygame.key.get_pressed()
        move_dir = int(keys[pygame.K_d]) - int(keys[pygame.K_a])

        # Несколько фиксированных шагов DT на кадр (при 60 кадр/с — в среднем 3–4)
        while accumulator >= config.DT:
            scene.step(move_dir, config.DT)
            accumulator -= config.DT
        scene.update_forecasts()

        trap = scene.trap
        screen.fill(config.BACKGROUND_COLOR)
        draw_scene(screen, fonts, scene, selected, paused)
        draw_panel(screen, fonts["small"], trap.history, scene.t, trap.initial_energy,
                   critical_angle(trap.pendulum, trap.zone_width), method_names)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
