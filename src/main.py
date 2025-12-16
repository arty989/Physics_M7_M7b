import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from scipy.stats import rayleigh
from solver import Engine, Particle

# Используем стиль ggplot для красивых графиков
plt.style.use('ggplot')

# Глобальная переменная для паузы
is_paused = False


def validate_args(args):
    """Строгая проверка входных данных."""
    errors = []
    if args.N <= 0:
        errors.append(f"Число частиц (N) должно быть > 0, получено {args.N}")
    if args.g < 0:
        errors.append(f"Гравитация (g) не может быть отрицательной, получено {args.g}")
    if args.width <= 0 or args.height <= 0:
        errors.append("Размеры сосуда должны быть положительными")

    max_reasonable_N = 500
    if args.N > max_reasonable_N:
        errors.append(f"Слишком много частиц ({args.N}). Максимум ~ {max_reasonable_N}")

    if errors:
        print("ОШИБКА ВХОДНЫХ ДАННЫХ:")
        for e in errors:
            print(f" - {e}")
        sys.exit(1)


def init_simulation(args, W, H):
    sim = Engine(W, H, args.g)

    N = args.N
    rows = int(np.ceil(np.sqrt(N)))
    cols = int(np.ceil(N / rows))

    if args.mode == 'm7b':
        spawn_w = W / 2.0
        start_x = 0.0
    else:
        spawn_w = W
        start_x = 0.0

    r = 0.08
    if cols * 2 * r > spawn_w or rows * 2 * r > H:
        print(f"Ошибка: {N} частиц радиусом {r} не поместятся в заданную область.")
        sys.exit(1)

    dx = spawn_w / cols
    dy = H / rows

    count = 0
    for i in range(rows):
        for j in range(cols):
            if count >= N: break
            x = start_x + j * dx + dx / 2
            y = i * dy + dy / 2

            if args.mode == 'm7':
                v0 = 5.0
                angle = np.random.uniform(0, 2 * np.pi)
                vx = v0 * np.cos(angle)
                vy = v0 * np.sin(angle)
            else:
                vx = np.random.uniform(-3, 3)
                vy = np.random.uniform(-3, 3)

            try:
                p = Particle(count, x, y, vx, vy, r, 1.0)
                sim.add_particle(p)
                count += 1
            except Exception as e:
                print(f"Сбой создания частицы {count}: {e}")
    return sim


def run_app(args):
    validate_args(args)

    W, H = args.width, args.height
    sim = init_simulation(args, W, H)

    # === НАСТРОЙКА ОКНА ===
    fig = plt.figure(figsize=(16, 9), layout='constrained')
    fig.canvas.manager.set_window_title(f"Lab: {args.mode.upper()} (N={args.N}, g={args.g})")

    gs = GridSpec(2, 2, width_ratios=[1.4, 1], height_ratios=[1, 1], figure=fig)

    # --- 1. ОКНО СИМУЛЯЦИИ (Слева) ---
    ax_sim = fig.add_subplot(gs[:, 0])
    ax_sim.set_xlim(0, W)
    ax_sim.set_ylim(0, H)
    ax_sim.set_aspect('equal')
    # Заголовок теперь будет содержать статус, чтобы не перекрывать частицы
    base_title = "Визуализация движения"
    ax_sim.set_title(base_title, fontsize=14, fontweight='bold')
    ax_sim.set_xlabel("X [м]")
    ax_sim.set_ylabel("Y [м]")

    wall = plt.Rectangle((0, 0), W, H, fill=False, lw=3, color='black', zorder=10)
    ax_sim.add_patch(wall)

    if args.mode == 'm7b':
        ax_sim.axvline(W / 2, color='red', linestyle='--', lw=2, label='Перегородка')
        ax_sim.legend(loc='upper right')

    particles_scat = ax_sim.scatter([], [], s=60, c='steelblue', edgecolors='black', alpha=0.9, zorder=5)

    # --- 2. ГИСТОГРАММА (Справа Сверху) ---
    ax_hist = fig.add_subplot(gs[0, 1])
    ax_hist.set_title("Распределение скоростей", fontsize=12)
    ax_hist.set_xlabel("Скорость V [м/с]")
    ax_hist.set_ylabel("Плотность")
    ax_hist.set_xlim(0, 12)
    ax_hist.set_ylim(0, 0.6)

    n_bins = 30
    bins = np.linspace(0, 12, n_bins + 1)
    bar_rects = ax_hist.bar(bins[:-1], np.zeros(n_bins), width=bins[1] - bins[0], align='edge',
                            color='skyblue', edgecolor='white', alpha=0.8, label='Эксперимент')
    line_theory, = ax_hist.plot([], [], 'r-', lw=2.5, label='Теория (Рэлей)')
    ax_hist.legend(loc='upper right')

    # --- 3. ЗЕЛЕНЫЙ ГРАФИК (Справа Снизу) ---
    ax_stats = fig.add_subplot(gs[1, 1])
    line_stats, = ax_stats.plot([], [], color='green', lw=2, label='Текущее значение')

    if args.mode == 'm7b':
        ax_stats.set_title("Флуктуации числа частиц", fontsize=12)
        ax_stats.set_ylabel("Число частиц слева")
        ax_stats.axhline(args.N / 2, color='gray', linestyle='--', lw=2, label=f'Равновесие ({args.N // 2})')
        ax_stats.set_ylim(0, args.N)  # Фиксируем масштаб от 0 до N
    else:
        ax_stats.set_title("Закон сохранения энергии", fontsize=12)
        ax_stats.set_ylabel("Полная энергия [Дж]")
        # Здесь мы не ставим ylim сразу, сделаем это в цикле update

    ax_stats.set_xlabel("Время t [с]")
    ax_stats.grid(True, linestyle='--', alpha=0.7)
    ax_stats.legend(loc='lower right')

    # === ЛОГИКА ===
    dt_frame = 0.05

    def on_key(event):
        global is_paused
        if event.key == ' ':
            is_paused = not is_paused

    fig.canvas.mpl_connect('key_press_event', on_key)

    def update(frame):
        global is_paused

        if not is_paused:
            sim.step_to_time(sim.time + dt_frame)
            sim.update_stats(args.mode)

        # 1. Частицы
        coords = np.c_[[p.x for p in sim.particles], [p.y for p in sim.particles]]
        particles_scat.set_offsets(coords)

        # Обновляем заголовок со статусом (чтобы не было текста внутри графика)
        status_str = "[ПАУЗА]" if is_paused else "[ИДЕТ]"
        ax_sim.set_title(f"{base_title} | t={sim.time:.2f} c | {status_str}", fontsize=14)

        if frame % 3 == 0 or is_paused:
            # 2. Гистограмма
            vels = [np.sqrt(p.vx ** 2 + p.vy ** 2) for p in sim.particles]
            if vels:
                counts, _ = np.histogram(vels, bins=bins, density=True)
                for rect, h in zip(bar_rects, counts):
                    rect.set_height(h)

                if args.mode == 'm7' and np.std(vels) > 0.1:
                    x_plot = np.linspace(0, 12, 100)
                    try:
                        params = rayleigh.fit(vels)
                        y_plot = rayleigh.pdf(x_plot, *params)
                        line_theory.set_data(x_plot, y_plot)
                    except:
                        pass

            # 3. График статистики
            t_data = list(sim.stats_time)
            y_data = list(sim.stats_val1)
            line_stats.set_data(t_data, y_data)

            # --- СКРОЛЛИНГ И МАСШТАБ ---
            if t_data and not is_paused:
                # Авто-скролл времени
                current_t = t_data[-1]
                window = 20.0
                ax_stats.set_xlim(max(0, current_t - window), max(window, current_t))

                # --- ИСПРАВЛЕНИЕ "ПРЫГАЮЩЕЙ" ЭНЕРГИИ ---
                if args.mode == 'm7' and y_data:
                    # Для энергии мы форсируем масштаб, чтобы она не казалась шумом.
                    # Мы берем среднее значение и ставим границы +/- 10%
                    avg_energy = np.mean(y_data)
                    # Если энергия 5000, границы будут [4500, 5500].
                    # Линия будет идеально ровной посередине.
                    margin = avg_energy * 0.1
                    if margin == 0: margin = 1.0  # Защита от 0
                    ax_stats.set_ylim(avg_energy - margin, avg_energy + margin)

            # Для M7B масштаб уже зафиксирован (0, N) при инициализации

        return [particles_scat, line_stats] + list(bar_rects)

    ani = animation.FuncAnimation(fig, update, frames=None, interval=30, blit=False)
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['m7', 'm7b'], required=True, help="Режим")
    parser.add_argument('--N', type=int, default=200, help="Кол-во частиц")
    parser.add_argument('--g', type=float, default=0.0, help="Гравитация")
    parser.add_argument('--width', type=float, default=10.0, help="Ширина")
    parser.add_argument('--height', type=float, default=10.0, help="Высота")
    args = parser.parse_args()
    run_app(args)