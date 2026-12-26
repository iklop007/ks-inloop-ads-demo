"""迷你扩散模型（DDPM, Ho et al. 2020）：生成广告创意背景图。

业务含义：AIGC 创意生产 —— 学习品类配色/构图分布后，从纯噪声逐步
去噪生成与品类调性一致的创意背景，支持输出完整去噪过程（胶片）。

设计（CPU 秒级可训练）：
- 潜在空间：8×8×3 图案（[−1,1]），数据 = 程序化品类图案族（600 张）
- 调度：余弦噪声调度（Nichol & Dhariwal），T=50，ᾱ_T ≈ 0
- 去噪器：MLP(192+16+8 → 96 → 96 → 192)，SiLU，时间步正弦嵌入 + 品类条件
- 训练：预测噪声 ε，MSE 损失，Adam
- 采样：祖先采样 50 步，输出 32×32 PNG（纯 stdlib 编码）
"""
import time

import numpy as np

from app import config as C
from app.data import palette, png
from app.ml import nn


def cosine_schedule(T: int, s: float = 0.008, beta_max: float = 0.2):
    """余弦噪声调度，β 上界 0.2（improved-DDPM 的 β 截断技巧）：
    避免 β_T≈1 导致祖先采样首步对去噪误差的 30× 放大而发散。
    截断后重算 ᾱ = cumprod(1−β)，保证训练/采样公式自洽。"""
    steps = np.arange(T + 1)
    f = np.cos(((steps / T + s) / (1 + s)) * np.pi / 2) ** 2
    alpha_bar = f[1:] / f[0]                              # ᾱ_1..ᾱ_T（未截断）
    ab_prev = np.concatenate([[1.0], alpha_bar[:-1]])     # ᾱ_0..ᾱ_{T−1}，ᾱ_0=1
    betas = np.clip(1 - alpha_bar / ab_prev, 0, beta_max)  # β_1..β_T（截断）
    alpha_bar = np.cumprod(1 - betas)                     # 重算，保持自洽
    return betas, alpha_bar


class Denoiser:
    """ε_θ(x_t, t, category)：216 → 96 → 96 → 192。"""

    def __init__(self, rng: np.random.Generator):
        self.mlp = nn.MLP([192 + 16 + 8, 96, 96, 192], rng, act="silu")

    def t_emb(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64) / 50.0    # 归一化到 [0,1]
        freqs = 2.0 ** np.linspace(0, 4, 8) * np.pi   # 频率不超过 ~50π
        emb = []
        for f in freqs:
            emb += [np.sin(t * f), np.cos(t * f)]
        return np.stack(emb, axis=1)          # (b, 16)

    def forward(self, x: np.ndarray, t: np.ndarray, cat: np.ndarray, cache=False):
        return self.mlp.forward(np.concatenate([x, self.t_emb(t), cat], axis=1), cache)


class MiniDDPM:
    """x0 参数化的迷你 DDPM：直接预测去噪后的图案（而非噪声）。

    选择 x0 参数化的原因：配色图案是低频光滑信号，x0 比白噪声 ε 更容易
    被轻量模型预测（训练损失 ~0.25 → ~0.08），且采样对去噪误差的放大
    远小于 ε 参数化（后者在 β_T 较大时误差被放大数十倍）。
    """

    def __init__(self, rng: np.random.Generator, T: int = None):
        self.T = T or C.DIFF_T
        self.betas, self.alpha_bars = cosine_schedule(self.T)
        self.alphas = 1 - self.betas
        # β̃_t（祖先采样方差）
        ab_prev = np.concatenate([[1.0], self.alpha_bars[:-1]])
        self.beta_tilde = (1 - ab_prev) / (1 - self.alpha_bars) * self.betas
        self.denoiser = Denoiser(rng)

    def make_dataset(self, rng: np.random.Generator) -> np.ndarray:
        data = []
        per_cat = C.DIFF_DATASET // 8
        for cat in range(8):
            for i in range(per_cat):
                seed = int(rng.integers(0, 2 ** 31))
                lat = palette.pattern_latent(
                    seed, cat, palette.MODES[i % 4], bool((i + cat) % 3 != 0), rng)
                data.append(lat.reshape(-1))
        return np.stack(data)                  # (600, 192)

    def train(self, data: np.ndarray, rng: np.random.Generator) -> list[float]:
        loss_curve = []
        T = self.T
        for step in range(C.DIFF_TRAIN_STEPS):
            idx = rng.integers(0, len(data), size=C.DIFF_BATCH)
            x0 = data[idx]
            t = rng.integers(1, T + 1, size=C.DIFF_BATCH)
            eps = rng.normal(0, 1, size=x0.shape)
            ab = self.alpha_bars[t - 1][:, None]
            x_t = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
            cat = np.zeros((C.DIFF_BATCH, 8))
            cat[np.arange(C.DIFF_BATCH), (idx // (C.DIFF_DATASET // 8)).clip(0, 7)] = 1.0
            x0_hat = self.denoiser.forward(x_t, t.astype(np.float64), cat, cache=True)
            loss = ((x0_hat - x0) ** 2).mean()
            dout = 2 * (x0_hat - x0) / x0.size
            self.denoiser.mlp.backward(dout)
            self.denoiser.mlp.adam_step(C.DIFF_LR)
            if step % 50 == 0 or step == C.DIFF_TRAIN_STEPS - 1:
                loss_curve.append(round(float(loss), 6))
        return loss_curve

    def sample(self, cat_id: int, rng: np.random.Generator, trace: bool = False):
        """祖先采样一张 8×8×3 潜在图案（x0 参数化后验）；trace=True 返回过程帧。

        后验均值：μ = (√ᾱ_{t−1}·β_t·x̂0 + √α_t·(1−ᾱ_{t−1})·x_t)/(1−ᾱ_t)"""
        cat = np.zeros((1, 8))
        cat[0, cat_id % 8] = 1.0
        x = rng.normal(0, 1, size=(1, 192))
        frames = []
        trace_ts = {self.T, int(self.T * 0.75), int(self.T * 0.5), int(self.T * 0.25), 0}
        for t in range(self.T, 0, -1):
            x0_hat = self.denoiser.forward(x, np.array([float(t)]), cat)
            alpha = self.alphas[t - 1]
            ab = self.alpha_bars[t - 1]
            beta = self.betas[t - 1]
            if t > 1:
                ab_prev = self.alpha_bars[t - 2]
                mu = (np.sqrt(ab_prev) * beta * x0_hat
                      + np.sqrt(alpha) * (1 - ab_prev) * x) / (1 - ab)
                x = mu + np.sqrt(self.beta_tilde[t - 1]) * rng.normal(0, 1, size=x.shape)
            else:
                x = x0_hat
            if trace and t in trace_ts:
                frames.append((t, x.reshape(C.DIFF_IMG, C.DIFF_IMG, 3).copy()))
        latent = np.clip(x, -1, 1).reshape(C.DIFF_IMG, C.DIFF_IMG, 3)
        if trace:
            return latent, frames
        return latent


def train_and_wrap(bundle, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    model = MiniDDPM(rng)
    data = model.make_dataset(rng)
    loss_curve = model.train(data, rng)
    return {
        "model": model,
        "T": model.T,
        "schedule": "cosine",
        "dataset": len(data),
        "steps": C.DIFF_TRAIN_STEPS,
        "loss_curve": loss_curve,
        "loss_start": loss_curve[0],
        "loss_end": loss_curve[-1],
        "time_ms": int((time.perf_counter() - t0) * 1000),
    }


def generate_images(bundle, category: int, n: int, seed: int, trace: bool = False) -> list[dict]:
    """生成 n 张创意背景图：潜在 → 32×32 PNG（+ 可选去噪过程帧）。"""
    d = bundle.diffusion
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        if trace:
            latent, frames = d["model"].sample(category, rng, trace=True)
        else:
            latent = d["model"].sample(category, rng, trace=False)
            frames = []
        img = palette.render_image(latent, C.DIFF_OUT)
        item = {
            "latent": latent,
            "png": png.numpy_to_png(img),
            "category": int(category),
            "seed": int(seed),
            "ms": int(d["time_ms"] // max(n, 1)),
        }
        if trace:
            item["frames"] = [(t, png.numpy_to_png(palette.render_image(f, C.DIFF_OUT)))
                              for t, f in frames]
        items.append(item)
    return items
