import math
import heapq
from collections import deque

# Константы для численной стабильности
EPSILON = 1e-9
INFINITY = float('inf')


class EventType:
    PARTICLE = 0
    V_WALL = 1
    H_WALL = 2


class Particle:
    __slots__ = ['id', 'x', 'y', 'vx', 'vy', 'radius', 'mass', 'count']

    def __init__(self, idx, x, y, vx, vy, r, m):
        self.id = idx
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = r
        self.mass = m
        self.count = 0  # Количество столкновений (для инвалидации событий)

    def move(self, dt, g):
        """Обновляет координаты и скорость частицы за время dt."""
        self.x += self.vx * dt
        self.y += self.vy * dt - 0.5 * g * dt ** 2
        self.vy -= g * dt


class Event:
    __slots__ = ['time', 'a', 'b', 'type', 'count_a', 'count_b']

    def __init__(self, t, a, b, e_type):
        self.time = t
        self.a = a
        self.b = b
        self.type = e_type
        self.count_a = a.count
        self.count_b = b.count if b else -1

    def __lt__(self, other):
        # Для Priority Queue (heapq)
        return self.time < other.time

    def is_valid(self):
        """Валидация события: не изменились ли счетчики столкновений у частиц."""
        if self.a.count != self.count_a: return False
        if self.b and self.b.count != self.count_b: return False
        return True


class Engine:
    def __init__(self, width, height, g=0.0):
        self.W = width
        self.H = height
        self.g = g
        self.particles = []
        self.pq = []  # Очередь событий
        self.time = 0.0

        # История для графиков
        # ВАЖНО: Убрали maxlen, чтобы хранить всю историю для прокрутки
        self.stats_time = deque()
        self.stats_val1 = deque()  # Энтропия / N_left
        self.stats_val2 = deque()  # Дополнительный параметр

    def add_particle(self, p):
        # Жесткая коррекция границ при спавне, чтобы не застряли в стене
        # p.radius + EPSILON гарантирует, что центр не на самой границе
        p.x = max(p.radius + EPSILON, min(self.W - p.radius - EPSILON, p.x))
        p.y = max(p.radius + EPSILON, min(self.H - p.radius - EPSILON, p.y))

        self.particles.append(p)
        self.predict(p)

    def solve_quadratic(self, a, b, c):
        """Решает at^2 + bt + c = 0, возвращает минимальный положительный корень."""
        if abs(a) < 1e-15:  # Линейное уравнение
            if abs(b) < 1e-15: return None
            t = -c / b
            return t if t > EPSILON else None

        d = b * b - 4 * a * c
        if d < 0: return None
        sqrt_d = math.sqrt(d)
        t1 = (-b - sqrt_d) / (2 * a)
        t2 = (-b + sqrt_d) / (2 * a)

        valid_roots = [t for t in [t1, t2] if t > EPSILON]
        return min(valid_roots) if valid_roots else None

    def predict(self, a):
        """Предсказывает следующее событие для частицы a."""
        if a is None: return

        # 1. Столкновения с другими частицами
        for b in self.particles:
            if a.id == b.id: continue

            # Переходим в систему отсчета частицы A.
            # Относительное ускорение = 0 (гравитация одинакова), движение прямолинейное.
            dx, dy = b.x - a.x, b.y - a.y
            dvx, dvy = b.vx - a.vx, b.vy - a.vy

            dvdr = dx * dvx + dy * dvy
            if dvdr >= 0: continue  # Частицы удаляются друг от друга

            dvdv = dvx * dvx + dvy * dvy
            drdr = dx * dx + dy * dy
            sigma = a.radius + b.radius

            # Квадратное уравнение для времени столкновения
            D = dvdr ** 2 - dvdv * (drdr - sigma ** 2)
            if D < 0: continue

            dt = -(dvdr + math.sqrt(D)) / dvdv

            if dt > EPSILON:
                heapq.heappush(self.pq, Event(self.time + dt, a, b, EventType.PARTICLE))

        # 2. Вертикальные стенки (X) - Движение равномерное по X
        if a.vx > 0:
            dt_vw = (self.W - a.radius - a.x) / a.vx
        elif a.vx < 0:
            dt_vw = (a.radius - a.x) / a.vx
        else:
            dt_vw = INFINITY

        if dt_vw > EPSILON and dt_vw != INFINITY:
            heapq.heappush(self.pq, Event(self.time + dt_vw, a, None, EventType.V_WALL))

        # 3. Горизонтальные стенки (Y) - Пол и Потолок - Равноускоренное
        for y_target in [a.radius, self.H - a.radius]:
            # y(t) = y + vy*t - 0.5*g*t^2 = y_target
            # 0.5*g*t^2 - vy*t + (y_target - y) = 0
            A = 0.5 * self.g
            B = -a.vy
            C = y_target - a.y

            dt_hw = self.solve_quadratic(A, B, C)
            if dt_hw is not None:
                heapq.heappush(self.pq, Event(self.time + dt_hw, a, None, EventType.H_WALL))

    def step_to_time(self, target_time):
        """Основной цикл: обрабатывает все события до target_time."""
        while self.pq and self.pq[0].time <= target_time:
            evt = heapq.heappop(self.pq)
            if not evt.is_valid(): continue

            # 1. Двигаем ВСЕ частицы до момента события
            dt = evt.time - self.time
            for p in self.particles:
                p.move(dt, self.g)
            self.time = evt.time

            # 2. Обрабатываем столкновение
            if evt.type == EventType.PARTICLE:
                self.resolve_particle(evt.a, evt.b)
                evt.a.count += 1
                evt.b.count += 1
                self.predict(evt.a)
                self.predict(evt.b)
            elif evt.type == EventType.V_WALL:
                evt.a.vx = -evt.a.vx
                evt.a.count += 1
                self.predict(evt.a)
            elif evt.type == EventType.H_WALL:
                evt.a.vy = -evt.a.vy  # Упругий удар о пол/потолок
                evt.a.count += 1
                self.predict(evt.a)

        # 3. Двигаем остаток времени до конца кадра
        dt_rem = target_time - self.time
        for p in self.particles:
            p.move(dt_rem, self.g)
        self.time = target_time

    def resolve_particle(self, a, b):
        """Упругий удар двух дисков."""
        dx, dy = b.x - a.x, b.y - a.y
        dist = math.hypot(dx, dy)
        if dist == 0: return
        nx, ny = dx / dist, dy / dist

        dvx, dvy = b.vx - a.vx, b.vy - a.vy
        vn = dvx * nx + dvy * ny
        if vn > 0: return  # Уже разлетаются (численная погрешность)

        # Обмен импульсом (для равных масс упрощается, но пишем общую формулу)
        J = -(2 * a.mass * b.mass * vn) / (a.mass + b.mass)
        fx, fy = J * nx, J * ny

        a.vx -= fx / a.mass;
        a.vy -= fy / a.mass
        b.vx += fx / b.mass;
        b.vy += fy / b.mass

    def update_stats(self, mode):
        """Сохранение статистики для графиков."""
        self.stats_time.append(self.time)

        if mode == 'm7b':
            # Считаем число частиц в левой половине
            n_left = sum(1 for p in self.particles if p.x < self.W / 2)
            self.stats_val1.append(n_left)
        else:
            # Для M7 считаем энтропию конфигурации (примерное распределение по ячейкам 4x4)
            # Или просто сохраняем среднюю скорость для контроля
            ke = sum(0.5 * p.mass * (p.vx ** 2 + p.vy ** 2) for p in self.particles)
            self.stats_val1.append(ke)