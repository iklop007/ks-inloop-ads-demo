"""特征工程：84 维业务特征 + 1 维常数特征（=85），含文本/图像/图嵌入与交叉特征。

特征组布局（解释性面板按组聚合归因）：
  0:15   用户特征(16)    年龄桶5+性别1+城市3+设备1+活跃1+价格敏感1+兴趣4
  16:29  广告与上下文(14) 价格1+折扣1+质量1+出价1+场景1+品类8+时段1
  30:45  文本嵌入(16)    标题字符 n-gram 哈希（确定性哈希，可复现）
  46:61  图像特征(16)    8 维颜色直方 + 8 维统计（亮度/饱和度/梯度/构图）
  62:77  图嵌入(16)      用户 LightGCN 8 维 + 广告 LightGCN 8 维
  78:84  交叉特征(7)     兴趣×品类亲和、价格匹配、活跃×场景、时段×场景等
  84     常数特征(1)     归因时作为 bias 组
"""
import hashlib

import numpy as np

from app import config as C
from app.data import taxonomy

GROUPS = [
    ("用户特征", 16),
    ("广告与上下文", 14),
    ("文本嵌入", 16),
    ("图像特征", 16),
    ("图嵌入", 16),
    ("交叉特征", 7),
    ("常数(bias)", 1),
]
assert sum(g[1] for g in GROUPS) == C.X_DIM, "特征组维度必须等于 X_DIM"

GROUP_SLICES = {}
_pos = 0
for _name, _dim in GROUPS:
    GROUP_SLICES[_name] = slice(_pos, _pos + _dim)
    _pos += _dim


def _hash_token(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


def text_embedding(title: str, dim: int = C.TEXT_DIM) -> np.ndarray:
    """字符 bigram 确定性哈希 → 计数向量（含首尾哨兵），按长度归一。"""
    vec = np.zeros(dim)
    t = "^" + title + "$"
    bigrams = [t[i:i + 2] for i in range(len(t) - 1)]
    for bg in bigrams:
        vec[_hash_token(bg) % dim] += 1.0
    if bigrams:
        vec /= len(bigrams)
    return vec


def image_features(latent: np.ndarray) -> np.ndarray:
    """8×8×3 潜在图案 → 16 维图像特征（8 颜色直方 + 8 统计）。"""
    rgb = (np.asarray(latent) + 1) / 2
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # 8 维颜色直方：三通道正负符号组合 × 平均亮度
    idx = ((r > 0.5).astype(int) * 4 + (g > 0.5).astype(int) * 2 + (b > 0.5).astype(int))
    bright = rgb.mean(axis=-1)
    hist = np.zeros(8)
    for k in range(8):
        m = idx == k
        hist[k] = bright[m].mean() if m.any() else 0.0
    # 8 维统计
    gy, gx = np.gradient(bright)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    sat = (rgb.max(axis=-1) - rgb.min(axis=-1))
    center = bright[2:6, 2:6].mean()
    edge = (np.concatenate([bright[0], bright[-1], bright[:, 0], bright[:, -1]]).mean())
    stats = np.array([
        bright.mean(), bright.std(),
        sat.mean(), grad_mag.mean(),
        center, edge,
        (r - b).mean(), (g - (r + b) / 2).mean(),
    ])
    stats = np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([hist / max(hist.sum(), 1e-9), np.clip(stats, -1, 1)])


def build(bundle) -> dict:
    """构建特征矩阵与按行装配所需的所有辅助数组。"""
    rng = np.random.default_rng(bundle.seed)
    users, ads = bundle.users, bundle.ads
    n_u, n_a = C.N_USERS, C.N_ADS

    # ---- 用户特征 (600,16) ----
    user_feats = np.zeros((n_u, C.USER_DIM))
    interest_mat = np.zeros((n_u, 4))
    ps = np.zeros(n_u)
    activity = np.zeros(n_u)
    device = np.zeros(n_u)
    for u in users:
        i = u["id"]
        age = np.zeros(5); age[u["age_bucket"]] = 1
        city = np.zeros(3); city[u["city_tier"]] = 1
        user_feats[i] = np.concatenate([age, [u["gender"]], city,
                                        [u["device"], u["activity"], u["price_sens"]],
                                        u["interest"]])
        interest_mat[i] = u["interest"]
        ps[i], activity[i], device[i] = u["price_sens"], u["activity"], u["device"]

    # ---- 广告特征 (240,13) ----
    ad_feats = np.zeros((n_a, C.AD_TAB_DIM - 1))
    cat_of = np.zeros(n_a, dtype=np.int32)
    scene = np.zeros(n_a)
    discount = np.zeros(n_a)
    quality = np.zeros(n_a)
    price = np.zeros(n_a)
    for a in ads:
        i = a["id"]
        cat = np.zeros(8); cat[a["category"]] = 1
        ad_feats[i] = np.concatenate([[a["price"] / 2000.0, a["discount"], a["quality"],
                                       a["bid"] / 60.0, a["scene"]], cat])
        cat_of[i] = a["category"]
        scene[i], discount[i], quality[i], price[i] = a["scene"], a["discount"], a["quality"], a["price"]

    # ---- 文本嵌入 ----
    text_mat = np.stack([text_embedding(a["title"]) for a in ads])   # (240,16)

    # ---- 图像特征（用构建时存储的潜在图案，保证与图片字节一致）----
    img_mat = np.stack([image_features(np.asarray(bundle.ad_latents[a["id"]])) for a in ads])

    # ---- 品类辅助 ----
    group_mat = np.array([taxonomy.category_group_vec(c["id"]) for c in taxonomy.CATEGORIES])  # (8,4)
    band_norm = np.array([{"低": 0.15, "中": 0.5, "高": 0.85}[c["price_band"]]
                          for c in taxonomy.CATEGORIES])

    # ---- LightGCN 初始节点特征（图模块使用）----
    init_user = user_feats.copy()
    init_ad = np.concatenate([ad_feats, text_mat, img_mat], axis=1)   # (240,45)

    feats = {
        "user_feats": user_feats, "ad_feats": ad_feats,
        "text_mat": text_mat, "img_mat": img_mat,
        "init_user": init_user, "init_ad": init_ad,
        # 按行装配用的原始数组
        "interest_mat": interest_mat, "ps": ps, "activity": activity, "device": device,
        "cat_of": cat_of, "scene": scene, "discount": discount,
        "quality": quality, "price": price,
        "group_mat": group_mat, "band_norm": band_norm,
        "rng": rng,
    }
    return feats


def _cross(u_ids: np.ndarray, a_ids: np.ndarray, hour_norm: np.ndarray, feats: dict) -> np.ndarray:
    """7 维交叉特征（向量化）。"""
    cat = feats["cat_of"][a_ids]
    affinity = (feats["interest_mat"][u_ids] * feats["group_mat"][cat]).sum(axis=1)
    price_match = 1 - np.abs(feats["ps"][u_ids] - feats["band_norm"][cat])
    act_scene = feats["activity"][u_ids] * feats["scene"][a_ids]
    hour_scene = hour_norm * feats["scene"][a_ids]
    ps_disc = feats["ps"][u_ids] * feats["discount"][a_ids]
    dev_q = feats["device"][u_ids] * feats["quality"][a_ids]
    act_ps = feats["activity"][u_ids] * feats["ps"][u_ids]
    return np.stack([affinity, price_match, act_scene, hour_scene, ps_disc, dev_q, act_ps], axis=1)


def rows(bundle, u_ids: np.ndarray, a_ids: np.ndarray, hour_norm: np.ndarray) -> np.ndarray:
    """按行装配 X_DIM 维特征向量（含图嵌入与常数特征）。"""
    feats = bundle.feats
    u_ids = np.asarray(u_ids)
    a_ids = np.asarray(a_ids)
    hour_norm = np.asarray(hour_norm, dtype=np.float64)
    n = len(u_ids)
    if n == 0:
        return np.zeros((0, C.X_DIM))
    ad_hour = np.concatenate([feats["ad_feats"][a_ids], hour_norm[:, None]], axis=1)
    g_user = bundle.graph_user_emb[u_ids] if bundle.graph_user_emb is not None \
        else np.zeros((n, C.GRAPH_DIM // 2))
    g_ad = bundle.graph_ad_emb[a_ids] if bundle.graph_ad_emb is not None \
        else np.zeros((n, C.GRAPH_DIM // 2))
    x = np.concatenate([
        feats["user_feats"][u_ids],
        ad_hour,
        feats["text_mat"][a_ids],
        feats["img_mat"][a_ids],
        np.concatenate([g_user, g_ad], axis=1),
        _cross(u_ids, a_ids, hour_norm, feats),
        np.ones((n, 1)),
    ], axis=1)
    return x


def log_matrix(bundle, logs: dict) -> np.ndarray:
    """整份日志 → (n, X_DIM) 特征矩阵（训练/评估用，向量化一次构建）。"""
    return rows(bundle, logs["user_id"], logs["ad_id"], logs["hour"] / 23.0)
