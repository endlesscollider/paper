import math
import random

# InternVLA-A1.5 动作头演示：把一个"动作块"（12 个末端执行器路点）
# 从高斯噪声出发，用 K 步欧拉积分沿学到的速度场去噪。
# 真实模型里速度场 v(x, tau) 由网络预测；这里用解析的直线路径场
# v = a* - x0（每个点的速度恒指向自己的目标路点），积分几何完全一致。

K_STEPS = 6        # 欧拉积分步数（可改：1/2/4/12，看收敛快慢）
N_WAYPOINTS = 12   # 动作块长度（路点数，可改）
SEED = 7           # 换一个种子 = 换一组初始噪声
NOISE_STD = 1.4    # 初始噪声幅度

rng = random.Random(SEED)

# 目标动作块 a*：一段"抬起—越过—放下"的弧线路径，模拟把管子插进孔里。
targets = []
for i in range(N_WAYPOINTS):
    t = i / (N_WAYPOINTS - 1)
    targets.append([-1.6 + 3.2 * t, 0.55 + 1.1 * math.sin(math.pi * t)])

# 初始噪声 x0：从原点附近的高斯采样（推理时的起点）。
noise = [[rng.gauss(0, NOISE_STD), rng.gauss(0.3, NOISE_STD)] for _ in range(N_WAYPOINTS)]

# 直线路径的速度场：v(x, tau) = a* - x0，与 tau、x 无关 —— 这就是
# 训练网络去逼近的目标场。欧拉更新：x <- x + v * (1/K)。
points = [list(p) for p in noise]
dt = 1.0 / K_STEPS

def lerp_color(c1, c2, t):
    return "#" + "".join(
        f"{round(a + (b - a) * t):02x}" for a, b in zip(c1, c2))

BLUE = (0x21, 0x96, 0xf3)
ORANGE = (0xff, 0x98, 0x00)

frames = []

def build_frame(step, tau):
    objects = [{"type": "segment", "from": [-3.4, 0], "to": [3.4, 0],
                "stroke": "#475569", "width": 3, "label": "table"}]
    # 目标路径连线 + 目标路点（灰色小方块），让读者看清"要去哪"。
    for i in range(N_WAYPOINTS - 1):
        objects.append({"type": "segment", "from": targets[i], "to": targets[i + 1],
                        "stroke": "#b0bec5", "width": 1.5})
    for tx, ty in targets:
        objects.append({"type": "polygon",
                        "points": [[tx - 0.045, ty], [tx, ty + 0.045],
                                   [tx + 0.045, ty], [tx, ty - 0.045]],
                        "fill": "#eceff1", "stroke": "#90a4ae"})
    mean_err = 0.0
    for i, (px, py) in enumerate(points):
        t = i / (N_WAYPOINTS - 1)
        color = lerp_color(BLUE, ORANGE, t)
        # 噪声起点（淡灰小圆）与恒定速度方向（橙色短线段，长度按 0.22 缩放）。
        objects.append({"type": "circle", "x": noise[i][0], "y": noise[i][1],
                        "radius": 0.05, "fill": "#cfd8dc"})
        vx, vy = targets[i][0] - noise[i][0], targets[i][1] - noise[i][1]
        objects.append({"type": "segment", "from": [px, py],
                        "to": [px + 0.22 * vx, py + 0.22 * vy],
                        "stroke": "#ff9800", "width": 1.5})
        objects.append({"type": "circle", "x": px, "y": py, "radius": 0.085,
                        "fill": color, "stroke": "#263238", "label": f"a{i}"})
        mean_err += math.hypot(px - targets[i][0], py - targets[i][1])
    mean_err /= N_WAYPOINTS
    frames.append({"objects": objects,
                   "metrics": {"step": f"{step}/{K_STEPS}", "tau": f"{tau:.2f}",
                               "mean error to targets": f"{mean_err:.3f}"}})

build_frame(0, 0.0)
for k in range(1, K_STEPS + 1):
    for i in range(N_WAYPOINTS):
        vx = targets[i][0] - noise[i][0]
        vy = targets[i][1] - noise[i][1]
        points[i][0] += vx * dt
        points[i][1] += vy * dt
    build_frame(k, k * dt)

print(f"K={K_STEPS} steps, N={N_WAYPOINTS} waypoints, seed={SEED}")
for i in range(N_WAYPOINTS):
    err = math.hypot(points[i][0] - targets[i][0], points[i][1] - targets[i][1])
    print(f"waypoint {i}: error {err:.4f}")

simulation = {"bounds": [-3.4, -0.4, 3.4, 2.4], "fps": 2, "loop": True, "frames": frames}
