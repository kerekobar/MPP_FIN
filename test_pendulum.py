"""Проверки физики, прогноза и настроек. Запуск из папки проекта: python -m unittest -v"""

import math
import unittest

import config
from collision import rod_rect_contact
from config_experiments import MULTI_PASS_DELAY, RESTITUTIONS
from experiment_impact import scenarios
from impact import find_contact, resolve_impact
from physics import Pendulum
from render import View
from scene import CAUGHT, MULTI, PARAMS, PASSED, SINGLE, Scene, change_param

REACH_ABS_TOL = 1e-12       # погрешность сложения длин при проверке границы полосы, м


def advance(scene, seconds, direction=0):
    for _ in range(round(seconds / config.DT)):
        scene.step(direction, config.DT)


def edit(scene, label, steps):
    param = next(p for p in PARAMS if p.label == label)
    for _ in range(abs(steps)):
        change_param(scene, param, 1 if steps > 0 else -1)


class ParametersTest(unittest.TestCase):
    def test_pivot_motion_is_shared_across_tab_and_reset(self):
        scene = Scene(MULTI)
        advance(scene, 0.3)
        for label, steps in (("A_о", 2), ("Ω_о", 4)):
            scene.select_next()
            scene.update_forecasts()
            edit(scene, label, steps)
            self.assertTrue(all(tr.forecast.dirty for tr in scene.traps))

        self.assertAlmostEqual(scene.t, 0.3)
        scene.update_forecasts()
        advance(scene, 0.5)
        for tr in scene.traps:
            p = tr.pendulum
            x, y = p.pivot_position(scene.t)
            self.assertAlmostEqual(x - p.pivot_x, 0.10 * math.sin(1.70 * scene.t))
            self.assertEqual(y, p.pivot_y)
            self.assertFalse(tr.forecast.dirty)
            self.assertEqual(tr.forecast.samples[0][:3], (scene.t, tr.theta, tr.omega))

        scene.reset_all()
        for tr in scene.traps:
            self.assertEqual(tr.pendulum.pivot_amplitude, 0.10)
            self.assertEqual(tr.pendulum.pivot_frequency, 1.70)

    def test_shared_amplitude_fits_every_trap(self):
        scene = Scene(MULTI)
        edit(scene, "L", 1)
        self.assertEqual([tr.pendulum.rod_length for tr in scene.traps], [1.1, 1.4, 1.9])
        scene.select_next()
        edit(scene, "A_о", 4)
        for tr in scene.traps:
            p = tr.pendulum
            self.assertEqual(p.pivot_amplitude, 0.05)
            self.assertLessEqual(p.pivot_amplitude + p.rod_length + p.disk_radius,
                                 tr.reach_limit + REACH_ABS_TOL)
        edit(scene, "A_о", -1)
        self.assertTrue(all(tr.pendulum.pivot_amplitude == 0 for tr in scene.traps))

        single = Scene(SINGLE)
        edit(single, "A_о", 10)
        self.assertEqual(single.trap.pendulum.pivot_amplitude, 0.5)

    def test_signed_angles(self):
        for direction, expected in ((-1, -70), (1, -60), (13, 0)):
            scene = Scene(MULTI)
            scene.select_next()
            edit(scene, "θ₀", direction)
            self.assertAlmostEqual(math.degrees(scene.trap.theta), expected)
            self.assertEqual(scene.trap.theta, scene.trap.theta0)

    def test_initial_energy_belongs_to_round(self):
        scene = Scene()
        advance(scene, 0.5)
        trap = scene.trap
        history = list(trap.history.samples)
        edit(scene, "m_д", 8)
        self.assertAlmostEqual(trap.initial_energy, 88.29)
        self.assertEqual(list(trap.history.samples), history)
        scene.new_round()
        self.assertAlmostEqual(trap.initial_energy, 166.77)
        for label in ("L", "R", "m_ст"):
            edit(scene, label, -1)
            self.assertAlmostEqual(trap.initial_energy, 166.77)

    def test_large_start_angles_fit_view(self):
        for steps in (-36, 12):
            scene = Scene()
            edit(scene, "θ₀", steps)
            view = View.for_scene(scene)
            p = scene.trap.pendulum
            _, y = view.to_screen(*p.blade_world(scene.trap.theta))
            self.assertGreaterEqual(y - view.length(p.disk_radius), config.TEXT_MARGIN_PX)


class ContactTest(unittest.TestCase):
    def test_rod_side_and_diagonal(self):
        hit = rod_rect_contact(0, 0, 0, -2, 0.04, 0.01, 0.51, -1.5, -1.0)
        self.assertEqual(hit.normal, (-1, 0))
        self.assertAlmostEqual(hit.depth, 0.01)
        self.assertAlmostEqual(hit.point[0], 0.01)
        self.assertAlmostEqual(hit.point[1], -1.25)
        # Прямоугольник внутри габаритов наклонного стержня, но далеко от него.
        self.assertIsNone(rod_rect_contact(0, 0, 2, -2, 0.04, 0, 0.5, -2, -1.5))
        hit = rod_rect_contact(0, 0, 2, -2, 0.04, 1, 1.5, -0.99, -0.49)
        self.assertAlmostEqual(hit.depth, 0.02 - 0.01 / math.sqrt(2))
        self.assertAlmostEqual(hit.point[0], 1)
        self.assertAlmostEqual(hit.point[1], -0.99)

    def test_real_air_gap_and_impulses(self):
        pendulum = Pendulum()
        cases = list(scenarios(pendulum))
        for case, gap, part in zip(cases, (0, 0, 0.10, 0.98),
                                   ("диск", "диск", "диск", "стержень"), strict=True):
            name, theta, omega, make = case
            for e in RESTITUTIONS:
                with self.subTest(case=name, restitution=e):
                    player = make()
                    self.assertAlmostEqual(player.bottom + config.FLOOR_DEPTH, gap)
                    self.assertEqual(player.on_ground, gap == 0)
                    contact = find_contact(pendulum, theta, player)
                    self.assertEqual(contact.part, part)
                    new_omega, hit = resolve_impact(pendulum, omega, player, contact, e)
                    self.assertNotEqual(new_omega, omega)
                    self.assertAlmostEqual(hit.u_after, -e * hit.u_before)
                    self.assertAlmostEqual(hit.ke_after - hit.ke_before,
                                           -0.5 * (1 - e**2) * hit.m_eff * hit.u_before**2)


class RunTest(unittest.TestCase):
    def check_run(self, scene, jump=False):
        """Прогноз не должен двигать тела. Затем воспроизводим это же управление."""
        before = (scene.t, vars(scene.player).copy(), [(t.theta, t.omega) for t in scene.traps])
        pred = scene.predict_run(jump)
        self.assertEqual(before, (scene.t, vars(scene.player), [(t.theta, t.omega) for t in scene.traps]))
        if jump:
            scene.jump()
        for _ in range(round(config.FORECAST_HORIZON / config.DT)):
            scene.step(1, config.DT)
            if scene.outcome:
                break
        self.assertIsNotNone(scene.outcome)
        self.assertEqual(scene.outcome, pred.outcome)
        self.assertAlmostEqual(scene.t - before[0], pred.elapsed)
        if scene.last_impact:
            self.assertEqual(pred.part, scene.last_impact.part)

    def test_zone_and_path_are_distinct(self):
        for mode, start, free, outcome in ((SINGLE, 0, True, CAUGHT),
                                           (SINGLE, 1, True, PASSED),
                                           (MULTI, 0, True, CAUGHT),
                                           (MULTI, MULTI_PASS_DELAY, False, PASSED)):
            with self.subTest(mode=mode, start=start):
                scene = Scene(mode)
                advance(scene, start)
                scene.update_forecasts()
                self.assertEqual(scene.zone_status().free_now, free)
                self.check_run(scene)
                self.assertEqual(scene.outcome, outcome)

    def test_short_pendulum_leaves_room_below(self):
        scene = Scene()
        edit(scene, "L", -5)
        edit(scene, "θ₀", -11)
        self.check_run(scene)
        self.assertEqual(scene.outcome, PASSED)

    def test_jump_hits_rod(self):
        for start in (0, 40):
            scene = Scene()
            advance(scene, start)
            advance(scene, 0.45, 1)
            self.check_run(scene, jump=True)
            self.assertEqual(scene.outcome, CAUGHT)
            self.assertEqual(scene.last_impact.part, "стержень")

    def test_moving_pivot_and_running_player(self):
        for method in range(3):
            scene = Scene()
            scene.update_forecasts()
            scene.set_method(method)
            edit(scene, "A_о", 7)
            edit(scene, "M₀", 4)
            advance(scene, 0.12, -1)
            scene.jump()
            advance(scene, 0.1, 1)
            self.check_run(scene)


if __name__ == "__main__":
    unittest.main()
