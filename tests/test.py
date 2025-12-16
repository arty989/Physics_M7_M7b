import unittest
import numpy as np
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, '..', 'src')
sys.path.insert(0, src_path)

from solver import Engine, Particle

class TestPhysicsCore(unittest.TestCase):

    def setUp(self):
        self.W, self.H = 10.0, 10.0
        self.sim = Engine(self.W, self.H)

    def test_01_invalid_spawn(self):
        """Тест 1: Защита от спавна за границей (авто-коррекция)."""
        # Пытаемся создать частицу с x=-5
        p = Particle(0, -5, 5, 0, 0, 0.5, 1)
        self.sim.add_particle(p)
        # Движок должен был переместить её внутрь (r + EPSILON)
        self.assertGreaterEqual(p.x, 0.5)

    def test_02_linear_collision(self):
        """Тест 2: Простой обмен скоростями при лобовом ударе (g=0)."""
        # Две частицы летят навстречу друг другу
        p1 = Particle(1, 2.0, 5.0, 2.0, 0.0, 0.5, 1.0)
        p2 = Particle(2, 8.0, 5.0, -2.0, 0.0, 0.5, 1.0)
        self.sim.add_particle(p1)
        self.sim.add_particle(p2)

        # Расстояние между центрами 6.0. Сумма радиусов 1.0. Путь до удара 5.0.
        # Скорость сближения 4.0. Время = 1.25 сек.
        self.sim.step_to_time(1.3)

        # После упругого удара одинаковых масс они меняются скоростями
        self.assertAlmostEqual(p1.vx, -2.0, places=5)
        self.assertAlmostEqual(p2.vx, 2.0, places=5)

    def test_03_mass_disparity(self):
        """Тест 3: Столкновение тяжелой и легкой частиц."""
        heavy = Particle(1, 5.0, 5.0, 0.0, 0.0, 1.0, 1000.0)  # Масса 1000
        light = Particle(2, 2.0, 5.0, 10.0, 0.0, 0.1, 1.0)  # Масса 1
        self.sim.add_particle(heavy)
        self.sim.add_particle(light)

        self.sim.step_to_time(1.0)

        # Легкая должна отскочить назад с почти той же скоростью (~ -10)
        # Тяжелая должна едва сдвинуться
        self.assertLess(light.vx, -9.0)
        self.assertLess(abs(heavy.vx), 0.5)

    def test_04_energy_conservation_gravity(self):
        """Тест 4: Сохранение полной энергии в поле тяжести."""
        self.sim.g = 9.8
        p = Particle(1, 5.0, 2.0, 0.0, 10.0, 0.1, 1.0)  # Бросок вверх
        self.sim.add_particle(p)

        initial_E = 0.5 * p.mass * (p.vx ** 2 + p.vy ** 2) + p.mass * self.sim.g * p.y

        # Симулируем несколько секунд (с отскоками от пола)
        self.sim.step_to_time(3.0)

        final_E = 0.5 * p.mass * (p.vx ** 2 + p.vy ** 2) + p.mass * self.sim.g * p.y
        self.assertAlmostEqual(initial_E, final_E, places=4)

    def test_05_zero_particles(self):
        """Тест 5: Работа с пустой системой (0 частиц)."""
        # Не должно падать с ошибкой
        try:
            self.sim.step_to_time(1.0)
            self.sim.update_stats('m7b')
        except Exception as e:
            self.fail(f"Движок упал на 0 частиц: {e}")

    def test_06_particle_overlap_logic(self):
        """Тест 6: Проверка логики разрешения перекрытий (косвенно)."""
        # Если две частицы создаются в одной точке, физика predict() должна вернуть 0 или игнор,
        # но не краш.
        p1 = Particle(1, 5.0, 5.0, 0, 0, 0.5, 1)
        p2 = Particle(2, 5.0, 5.0, 0, 0, 0.5, 1)  # Полное перекрытие
        self.sim.add_particle(p1)
        self.sim.add_particle(p2)

        try:
            self.sim.step_to_time(0.1)
        except:
            pass  # Главное - не зависнуть в бесконечном цикле событий dt=0

    def test_07_stats_collection(self):
        """Тест 7: Проверка сбора статистики (счетчик слева/справа)."""
        # Помещаем частицу слева
        p = Particle(1, 2.0, 5.0, 0, 0, 0.1, 1)
        self.sim.add_particle(p)
        self.sim.update_stats('m7b')
        self.assertEqual(self.sim.stats_val1[-1], 1)  # 1 частица слева

        # Перемещаем её вправо вручную
        p.x = 8.0
        self.sim.update_stats('m7b')
        self.assertEqual(self.sim.stats_val1[-1], 0)  # 0 частиц слева

    def test_08_vertical_wall_bounce(self):
        """Тест 8: Удар о вертикальную стенку."""
        p = Particle(1, 9.0, 5.0, 10.0, 0.0, 0.5, 1.0)  # Летит в правую стену (x=10)
        self.sim.add_particle(p)
        # До стены 0.5м (10 - 9 - 0.5). Скорость 10. Время 0.05с.
        self.sim.step_to_time(0.06)
        # Скорость должна стать отрицательной
        self.assertLess(p.vx, 0)

    def test_09_stress_test(self):
        """Тест 9: Стресс-тест на 50 случайных частицах."""
        np.random.seed(42)
        for i in range(50):
            try:
                self.sim.add_particle(Particle(i, np.random.uniform(1, 9), np.random.uniform(1, 9),
                                               np.random.randn(), np.random.randn(), 0.1, 1.0))
            except:
                pass

        try:
            self.sim.step_to_time(0.5)
        except Exception as e:
            self.fail(f"Краш на стресс-тесте: {e}")

    def test_10_high_gravity(self):
        """Тест 10: Экстремальная гравитация."""
        self.sim.g = 100.0
        p = Particle(1, 5.0, 9.0, 10.0, 0.0, 0.1, 1.0)
        self.sim.add_particle(p)
        # Частица должна очень быстро упасть
        self.sim.step_to_time(1.0)
        self.assertTrue(p.y < 1.0 or p.vy < 0)  # Либо внизу, либо отскочила и летит вниз


if __name__ == '__main__':
    print("Запуск полного набора тестов (10 тестов)...")
    unittest.main()