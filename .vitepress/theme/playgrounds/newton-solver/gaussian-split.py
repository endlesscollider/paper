# EnliveningGS 的力矩保持分裂：一条高斯带被弯成圆弧，
# 当一个高斯内部前后探针的旋转差超过 15° 时，沿长轴一分为二。
# 上排：不分裂——10 个直的高斯弦逼近弧线，出现多边形化的棱角。
# 下排：分裂——高斯越分越小、逐段重新取向，带越来越贴合真实弧线。

import math

H = 0.4            # 初始高斯间距（材料坐标）
N0 = 10            # 初始高斯个数
SIG0 = 0.19        # 初始长轴 σ（材料方向）
SIG_MINOR = 0.05   # 短轴（分裂只缩长轴，短轴不变）
THRESH = math.radians(15)      # 触发分裂的探针旋转差阈值
SQ2PI = math.sqrt(2 / math.pi)      # ≈ 0.798，子高斯偏移 = σ·√(2/π)
SQ1 = math.sqrt(1 - 2 / math.pi)    # ≈ 0.603，子高斯长轴 = σ·√(1-2/π)
KMAX = 0.55        # 最大曲率
T_RAMP = 3.0       # 曲率从 0 涨到 KMAX 用时
T_TOTAL = 4.0
FPS = 30

# 颜色按“代数”区分：第 0 代蓝、第 1 代橙、第 2 代粉。
GEN_COLOR = ["#2a78d6", "#eb6834", "#e87ba4", "#6250d6"]


def bend(s, k, mirror):
    # 材料坐标 s（沿带弧长）映射为圆弧上的位置；上排正常弯曲，下排镜像向下弯。
    if k < 1e-4:
        x, y = s, 0.0
    else:
        phi = k * s
        x = math.sin(phi) / k
        y = (1.0 - math.cos(phi)) / k
    return (x, -y) if mirror else (x, y)


def tangent(s, k, mirror):
    eps = 1e-3
    p1 = bend(s + eps, k, mirror)
    p2 = bend(s - eps, k, mirror)
    dx, dy = p1[0] - p2[0], p1[1] - p2[1]
    norm = math.hypot(dx, dy) + 1e-12
    return (dx / norm, dy / norm)


def ellipse(center, t_axis, sig_a, sig_b, color, alpha):
    # 用 18 边多边形近似一个椭圆（长轴沿 t_axis 方向）。
    nx, ny = -t_axis[1], t_axis[0]
    pts = []
    for i in range(18):
        th = 2 * math.pi * i / 18
        ca, sa = math.cos(th), math.sin(th)
        pts.append([
            center[0] + ca * sig_a * t_axis[0] + sa * sig_b * nx,
            center[1] + ca * sig_a * t_axis[1] + sa * sig_b * ny,
        ])
    return {"type": "polygon", "points": pts, "fill": color,
            "stroke": color, "alpha": alpha}


# 初始带：10 个高斯，材料坐标从 -1.8 到 +1.8。
splats = [
    {"s": (i - (N0 - 1) / 2) * H, "sig": SIG0, "opacity": 1.0, "gen": 0}
    for i in range(N0)
]

LANE_TOP = 1.75      # 上排（不分裂）基线高度
LANE_BOTTOM = -1.35  # 下排（分裂）基线高度

frames = []
steps = int(T_TOTAL * FPS) + 1
for step in range(steps):
    t = step / FPS
    k = KMAX * min(t / T_RAMP, 1.0)

    # ---- 下排：尝试分裂。每个高斯内部 ±3σ 探针的旋转差 = 6σκ。----
    new_splats = []
    max_angle = 0.0
    for g in splats:
        angle = 6.0 * g["sig"] * k
        max_angle = max(max_angle, angle)
        if angle > THRESH and g["gen"] < 3 and g["opacity"] > 0.05:
            off = SQ2PI * g["sig"]
            child_sig = SQ1 * g["sig"]
            for sign in (-1, 1):
                new_splats.append({
                    "s": g["s"] + sign * off,
                    "sig": child_sig,
                    "opacity": g["opacity"] * 0.5,
                    "gen": g["gen"] + 1,
                })
        else:
            new_splats.append(g)
    splats = new_splats

    objects = []

    # ---- 上排：不分裂。同样的 10 个高斯被搬运（只随中心旋转取向）。----
    for i in range(N0):
        s = (i - (N0 - 1) / 2) * H
        c = bend(s, k, mirror=False)
        t_ax = tangent(s, k, mirror=False)
        objects.append(ellipse((c[0], c[1] + LANE_TOP), t_ax,
                               SIG0, SIG_MINOR, "#9aa0a6", 0.55))

    # ---- 下排：分裂后的高斯，按代数着色。----
    for g in splats:
        c = bend(g["s"], k, mirror=True)
        t_ax = tangent(g["s"], k, mirror=True)
        objects.append(ellipse((c[0], c[1] + LANE_BOTTOM), t_ax,
                               g["sig"], SIG_MINOR,
                               GEN_COLOR[min(g["gen"], 3)], 0.75))

    # ---- 两条真实弧线中心线（灰色细线）作为“正确答案”参照。----
    for mirror, lane_y in ((False, LANE_TOP), (True, LANE_BOTTOM)):
        prev = None
        for j in range(61):
            s = -1.8 + 3.6 * j / 60
            p = bend(s, k, mirror)
            p = (p[0], p[1] + lane_y)
            if prev is not None:
                objects.append({"type": "segment",
                                "from": [prev[0], prev[1]], "to": [p[0], p[1]],
                                "stroke": "#c3c2b7"})
            prev = p

    total_opacity = sum(g["opacity"] for g in splats)
    facet = "平坦" if k < 0.08 else (f"{N0} 个直弦，棱角渐显" if k < 0.3 else f"{N0} 个直弦，棱角明显")
    frames.append({
        "time": t,
        "objects": objects,
        "metrics": {
            "t": f"{t:.2f} s",
            "曲率 κ": f"{k:.3f}",
            "上排 不分裂": facet,
            "下排 分裂后": f"{len(splats)} 个高斯",
            "最大探针旋转差": f"{math.degrees(max_angle):.1f}°（阈值 15°）",
            "透明度总和": f"{total_opacity:.2f}（守恒）",
        },
    })

# 力矩守恒自检：分裂只重新分配，不产生也不消灭 0/1/2 阶矩。
print(f"最终高斯数：{len(splats)}（初始 {N0}）")
print(f"透明度总和：{sum(g['opacity'] for g in splats):.6f} = 初始 {N0}")

# PhysicsPlayground 只重放预先算好的帧。
simulation = {"bounds": [-2.1, -2.4, 2.1, 2.75], "fps": FPS, "loop": True,
              "frames": frames}
