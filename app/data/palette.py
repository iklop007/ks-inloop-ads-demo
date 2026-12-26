"""品类配色盘 + 程序化图案生成（广告图与 Diffusion 潜在数据集共用同一图案族）。

图案定义在 8×8×3 的 [−1,1] 潜在空间上，广告图将其上采样到 32×32 输出。
Diffusion 学习的就是这个图案族的数据分布。
"""
import numpy as np

# 每品类 3 个主色（RGB 0-255）
CATEGORY_COLORS = {
    0: [(255, 108, 130), (255, 214, 224), (160, 60, 90)],   # 美妆：粉
    1: [(255, 166, 43), (255, 240, 200), (190, 90, 30)],    # 食品：橙
    2: [(90, 120, 255), (200, 220, 255), (40, 60, 160)],    # 服饰：蓝
    3: [(80, 200, 140), (225, 250, 235), (30, 120, 80)],    # 家居：绿
    4: [(120, 100, 255), (225, 220, 255), (70, 50, 180)],   # 数码：紫
    5: [(255, 200, 60), (255, 245, 215), (200, 140, 40)],   # 母婴：黄
    6: [(60, 200, 220), (220, 250, 255), (30, 130, 150)],   # 运动：青
    7: [(220, 170, 90), (255, 240, 220), (150, 100, 40)],   # 文玩：金
}

MODES = ["gradient", "radial", "bands", "blob"]


def _lerp(c1, c2, t):
    return c1 + (c2 - c1) * t


def pattern_latent(seed: int, cat_id: int, mode: str, highlight: bool, rng: np.random.Generator) -> np.ndarray:
    """生成 8×8×3 潜在图案，值域 [−1, 1]。"""
    cols = [np.asarray(c, dtype=np.float64) / 255.0 * 2 - 1 for c in CATEGORY_COLORS[cat_id]]
    gx, gy = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    rng2 = np.random.default_rng(seed)

    if mode == "gradient":
        ang = rng2.uniform(0, np.pi)
        d = np.cos(ang) * gx + np.sin(ang) * gy          # 投影方向
        t = (d + 1) / 2
        img = np.stack([_lerp(cols[0][c], cols[1][c], t) for c in range(3)], axis=-1)
    elif mode == "radial":
        cx, cy = rng2.uniform(-0.6, 0.6, size=2)
        r = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2) / 1.6
        t = np.clip(r, 0, 1)
        img = np.stack([_lerp(cols[1][c], cols[0][c], t) for c in range(3)], axis=-1)
    elif mode == "bands":
        ang = rng2.uniform(0, np.pi)
        d = np.cos(ang) * gx + np.sin(ang) * gy
        t = (np.sin(d * 4.5 + rng2.uniform(0, 6)) + 1) / 2
        img = np.stack([_lerp(cols[0][c], cols[1][c], t) for c in range(3)], axis=-1)
    else:  # blob：两色斑块混合
        cx, cy = rng2.uniform(-0.7, 0.7, size=2)
        r = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
        t = 1 / (1 + np.exp((r - 0.9) * 6))
        img = np.stack([_lerp(cols[0][c], cols[2][c], t) for c in range(3)], axis=-1)

    if highlight:  # 高亮徽章圆盘（影响亮度统计特征，供图像塔学习）
        hx, hy = rng2.uniform(-0.5, 0.5, size=2)
        hr = np.sqrt((gx - hx) ** 2 + (gy - hy) ** 2)
        mask = (hr < 0.55)[..., None]
        bright = np.ones(3) * rng2.uniform(0.55, 0.95)
        img = img * (1 - mask) + bright * mask

    return img + rng.normal(0, 0.03, size=img.shape)


def upsample_bilinear(latent: np.ndarray, out_size: int) -> np.ndarray:
    """8×8×3 → out_size×out_size×3 双线性上采样。"""
    h, w, _ = latent.shape
    ys = np.linspace(0, h - 1, out_size)
    xs = np.linspace(0, w - 1, out_size)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    tl = latent[y0][:, x0]
    tr = latent[y0][:, x1]
    bl = latent[y1][:, x0]
    br = latent[y1][:, x1]
    top = tl * (1 - fx[..., None]) + tr * fx[..., None]
    bot = bl * (1 - fx[..., None]) + br * fx[..., None]
    return top * (1 - fy[..., None]) + bot * fy[..., None]


def render_image(latent: np.ndarray, out_size: int = 32) -> np.ndarray:
    """潜在 → uint8 RGB 图像（加暗角与对比度）。"""
    img = upsample_bilinear(latent, out_size)
    img = np.clip(img * 1.08, -1, 1)
    gy, gx = np.meshgrid(np.linspace(-1, 1, out_size), np.linspace(-1, 1, out_size))
    vig = 1 - 0.18 * (gx ** 2 + gy ** 2) / 2
    img = img * vig[..., None]
    return np.clip((img + 1) / 2 * 255, 0, 255).astype(np.uint8)
