import math
import random

# 同一张桌子上，两种执行策略：
#   策略 A：看一眼、估个位置、一路走到底（plan once）。
#   策略 B：走一小步、再量一次、再走一小步（measure-act-measure）。
# 目标（黄油）在桌面上固定不动，但每次"量"都带误差。
# 把 MEASURE_BIAS 改成 0.03，就能看到"量也没用"的那种失败：
# 误差不是随机噪声而是系统性偏差时，反复测量不会收敛。
# 这正是工具派（K1 / Fast-RUA / PyRUA）坚持用标定算几何的原因。

SEED = 3
NOISE_STD = 0.030      # 每次测量的随机误差（米），可改大改小
MEASURE_BIAS = 0.0     # 测量器的系统性偏差（米）；0.03 会复现漂移失败
STEP = 0.030           # 每步最多走多远（米），K1 的 move_relative 是 3 cm
GAIN = 0.45            # 每次只走"剩余距离"的这一比例
MAX_TURNS = 26

TRUE_TARGET = (0.66, 0.34)
START = (0.14, 0.12)

rng = random.Random(SEED)


def measure():
    # 一次带噪声、可能带偏差的测量：这是"模型自己看图估三维"的抽象。
    return (TRUE_TARGET[0] + rng.gauss(MEASURE_BIAS, NOISE_STD),
            TRUE_TARGET[1] + rng.gauss(MEASURE_BIAS, NOISE_STD))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def step_toward(pos, goal, gain):
    # 朝目标走 min(步长, gain*剩余距离)，返回新位置。
    d = dist(pos, goal)
    if d < 1e-9:
        return pos
    travel = min(STEP, gain * d)
    return (pos[0] + (goal[0] - pos[0]) * travel / d,
            pos[1] + (goal[1] - pos[1]) * travel / d)


# 策略 A：只量一次，把整条路走完。它到最后都不知道自己偏了多少。
guess_a = measure()
pos_a = START
path_a = [pos_a]
for _ in range(MAX_TURNS):
    if dist(pos_a, guess_a) < 1e-4:
        break
    pos_a = step_toward(pos_a, guess_a, gain=1.0)
    path_a.append(pos_a)

# 策略 B：每一步都重新量，走向最新的估计，误差被反复"平均"掉。
pos_b = START
path_b = [pos_b]
residuals = []
for _ in range(MAX_TURNS):
    est = measure()
    residuals.append(dist(pos_b, est))
    if dist(pos_b, est) < STEP:
        pos_b = step_toward(pos_b, est, gain=GAIN)
        path_b.append(pos_b)
        break
    pos_b = step_toward(pos_b, est, gain=GAIN)
    path_b.append(pos_b)

# 两个策略最终离真值有多远——这才是"抓没抓住"的直接原因。
err_a = dist(path_a[-1], TRUE_TARGET)
err_b = dist(path_b[-1], TRUE_TARGET)

BLUE, ORANGE = "#2196f3", "#ff9800"
GREEN, GRAY = "#4caf50", "#90a4ae"

frames = []
n_frames = max(len(path_a), len(path_b))
for i in range(n_frames):
    objects = [
        # 桌面 + 真实目标。绿色圆是"物体真的在哪"，两种策略都看不见它。
        {"type": "segment", "from": [0.0, 0.02], "to": [0.95, 0.02],
         "stroke": "#b0bec5", "width": 2, "label": "table"},
        {"type": "circle", "x": TRUE_TARGET[0], "y": TRUE_TARGET[1],
         "radius": 0.032, "fill": "#c8e6c9", "stroke": GREEN, "width": 2,
         "label": "true cup"},
    ]

    # 策略 A 的轨迹（蓝）与它的唯一一次估计（灰方块）。
    for j in range(min(i + 1, len(path_a)) - 1):
        objects.append({"type": "segment", "from": list(path_a[j]),
                        "to": list(path_a[j + 1]), "stroke": BLUE, "width": 3})
    if i < len(path_a):
        objects.append({"type": "polygon",
                        "points": [[guess_a[0] - 0.018, guess_a[1]],
                                   [guess_a[0], guess_a[1] + 0.018],
                                   [guess_a[0] + 0.018, guess_a[1]],
                                   [guess_a[0], guess_a[1] - 0.018]],
                        "fill": "#bbdefb", "stroke": BLUE, "width": 1.5})
        objects.append({"type": "circle", "x": path_a[i][0], "y": path_a[i][1],
                        "radius": 0.016, "fill": BLUE, "stroke": "#1565c0",
                        "width": 2})

    # 策略 B 的轨迹（橙）。
    for j in range(min(i + 1, len(path_b)) - 1):
        objects.append({"type": "segment", "from": list(path_b[j]),
                        "to": list(path_b[j + 1]), "stroke": ORANGE, "width": 3})
    if i < len(path_b):
        objects.append({"type": "circle", "x": path_b[i][0], "y": path_b[i][1],
                        "radius": 0.016, "fill": ORANGE, "stroke": "#e65100",
                        "width": 2})

    frames.append({
        "time": i,
        "objects": objects,
        "metrics": {
            "turn": i,
            "A: last measurement": f"{guess_a[0]:.3f}, {guess_a[1]:.3f}",
            "A: distance to truth": f"{dist(path_a[min(i, len(path_a) - 1)], TRUE_TARGET) * 100:.1f} cm",
            "B: latest measurement": f"{residuals[min(i, len(residuals) - 1)] * 100:.1f} cm",
            "B: distance to truth": f"{dist(path_b[min(i, len(path_b) - 1)], TRUE_TARGET) * 100:.1f} cm",
        },
    })

print("strategy A (plan once)  final error:", f"{err_a * 100:.2f} cm")
print("strategy B (re-measure) final error:", f"{err_b * 100:.2f} cm")
print("last measurement error of B:", f"{residuals[-1] * 100:.2f} cm")

# PhysicsPlayground 只重放预先算好的帧，不做任何在线计算。
simulation = {
    "bounds": [-0.02, -0.02, 0.98, 0.56],
    "fps": 5,
    "loop": True,
    "frames": frames,
}
