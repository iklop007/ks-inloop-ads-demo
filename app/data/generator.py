"""合成数据生成器：快手直播电商风格的异构数据（用户/商家/广告/曝光日志/内容源域）。

关键设计：所有 CTR/CVR 信号都"埋"在特征工程可表达的维度上
（兴趣×品类亲和、价格匹配、促销词 n-gram、图像亮度、商家隐藏质量、
文图一致性交互等），保证精排/迁移/多模态/图学习各模块都能学到真实规律。
固定 seed 完全可复现；dataset_sha 用于校验可复现性。
"""
import hashlib

import numpy as np

from app import config as C
from app.data import palette, png, taxonomy, text

# 种植信号的基准截距（checkpoint 3 实测 CTR 后微调）
CTR_INTERCEPT = -6.05
CVR_INTERCEPT = -2.08
SRC_INTERCEPT = -2.0          # 源域（内容）互动率目标 ~0.25

MERCHANT_BANK = ["优选旗舰店", "源头工厂店", "严选小店", "爆款直播间", "品质甄选店", "老铁口碑店",
                 "产地直发店", "品牌折扣店", "甄品优选", "快手人气店", "源头供应链", "严选好物店"]


def _name_of(i: int, rng: np.random.Generator) -> str:
    return f"{rng.choice(MERCHANT_BANK)}{i + 1:02d}"


def generate(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cats = taxonomy.CATEGORIES
    band_norm = {"低": 0.15, "中": 0.5, "高": 0.85}
    band_price = {"低": (9.9, 99.0), "中": (59.0, 299.0), "高": (199.0, 1999.0)}

    # ---------- 用户 ----------
    users = []
    user_interest = np.zeros((C.N_USERS, 4))
    for i in range(C.N_USERS):
        interest = rng.dirichlet([1.2, 1.2, 1.0, 1.0])
        user_interest[i] = interest
        users.append({
            "id": i,
            "name": f"用户{i:03d}",
            "age_bucket": int(rng.integers(0, 5)),
            "gender": int(rng.integers(0, 2)),
            "city_tier": int(rng.integers(0, 3)),
            "device": float(rng.random()),
            "activity": float(rng.beta(2.2, 2.2)),
            "price_sens": float(rng.beta(2.0, 3.0)),
            "interest": [round(float(v), 3) for v in interest],
            "top_interests": [taxonomy.INTEREST_GROUPS[g]["name"] for g in
                              np.argsort(interest)[::-1][:2]],
        })

    # ---------- 商家 / 广告 ----------
    merchants, ads = [], []
    for m in range(C.N_MERCHANTS):
        hq = float(rng.beta(2.0, 2.0))          # 隐藏质量因子（图学习可部分恢复）
        cat_id = int(m % 8)
        merchants.append({"id": m, "name": _name_of(m, rng),
                          "category": cat_id, "hq_hidden": round(hq, 3)})
        for k in range(4):
            band = cats[cat_id]["price_band"]
            price = float(rng.uniform(*band_price[band]))
            discount = float(rng.uniform(0.05, 0.6))
            quality = float(np.clip(0.45 * hq + 0.55 * rng.beta(2.5, 2.5), 0.02, 0.98))
            scene = int(rng.random() < 0.3)
            bid_yuan = float(np.clip((0.4 + 1.1 * hq + rng.uniform(-0.3, 0.3)) * 25, 8, 60))
            promo_idx = int(rng.integers(0, 4))
            product_idx = int(rng.integers(0, 4))
            point_idx = int(rng.integers(0, 4))
            highlight = bool(rng.random() < 0.5)
            text_boost = 0.6 if promo_idx in (0, 3) else 0.0
            img_boost = 0.5 if highlight else -0.3
            ad_id = m * 4 + k
            ads.append({
                "id": ad_id,
                "merchant_id": m,
                "merchant": merchants[-1]["name"],
                "category": cat_id,
                "category_name": cats[cat_id]["name"],
                "price": round(price, 1),
                "discount": round(discount, 3),
                "quality": round(quality, 3),
                "scene": scene,
                "scene_name": taxonomy.SCENES[scene]["name"],
                "bid": round(bid_yuan, 2),
                "title": text.make_title(cat_id, promo_idx, product_idx, point_idx),
                "promo_idx": promo_idx, "product_idx": product_idx, "point_idx": point_idx,
                "image_seed": int(rng.integers(0, 2 ** 31)),
                "img_mode": palette.MODES[ad_id % 4],
                "highlight": highlight,
                "_text_boost": text_boost, "_img_boost": img_boost, "_hq": round(hq, 3),
            })

    # ---------- 广告图（8×8 潜在 → 32×32 PNG；潜在图案同时供图像特征提取）----------
    ad_images, ad_latents = {}, {}
    for a in ads:
        lat = palette.pattern_latent(a["image_seed"], a["category"], a["img_mode"], a["highlight"], rng)
        ad_images[a["id"]] = png.numpy_to_png(palette.render_image(lat, C.DIFF_OUT))
        ad_latents[a["id"]] = lat

    # ---------- 曝光日志（含点击/转化/花费/GMV）----------
    hour_w = np.array([2, 2, 1.5, 1, 1, 1.5, 2.5, 3.5, 4, 4.5, 4.5, 4,
                       4, 4.5, 4.5, 4.5, 4.5, 5, 6, 7, 6, 5, 4, 3])
    hour_w = hour_w / hour_w.sum()
    n_train = int(C.N_IMPRESSIONS * C.TRAIN_RATIO)
    n_test = C.N_IMPRESSIONS - n_train

    # 向量化辅助数组
    aff_all = user_interest @ np.array([c["group"] for c in cats]).T  # (N_USERS, 8)
    ad_scene = np.array([a["scene"] for a in ads])
    ad_cat = np.array([a["category"] for a in ads])
    ad_quality = np.array([a["quality"] for a in ads])
    ad_discount = np.array([a["discount"] for a in ads])
    ad_price = np.array([a["price"] for a in ads])
    ad_bid = np.array([a["bid"] for a in ads])
    ad_tb = np.array([a["_text_boost"] for a in ads])
    ad_ib = np.array([a["_img_boost"] for a in ads])
    ad_hq = np.array([a["_hq"] for a in ads])
    u_ps = np.array([u["price_sens"] for u in users])
    u_act = np.array([u["activity"] for u in users])
    u_dev = np.array([u["device"] for u in users])
    bn_arr = np.array([band_norm[c["price_band"]] for c in cats])
    scene_cvr = np.array([taxonomy.SCENES[s]["cvr_boost"] for s in (0, 1)])
    ad_ids_by_cat = [np.array([a["id"] for a in ads if a["category"] == c]) for c in range(8)]

    # ---------- 源域（迁移学习：种草互动信号，与广告曝光同构）----------
    # 业务含义：平台拥有海量"廉价"互动信号（点赞/收藏/种草），广告点击
    # 是稀缺信号。源域 = 用户×广告的互动标签，特征空间与广告域完全一致；
    # 但互动更多由兴趣与质量驱动，对价格/促销的敏感度更低 —— 与点击
    # 任务相关而不等价，是典型的迁移学习场景。
    src_user = rng.integers(0, C.N_USERS, size=C.N_SOURCE_ROWS).astype(np.int32)
    src_hour = rng.uniform(0, 1, size=C.N_SOURCE_ROWS)
    gmat = np.array([c["group"] for c in cats])
    pw_src = user_interest[src_user] @ gmat.T + 0.15
    cdf_src = np.cumsum(pw_src / pw_src.sum(axis=1, keepdims=True), axis=1)
    cat_src = (rng.random(C.N_SOURCE_ROWS)[:, None] >= cdf_src).sum(axis=1).clip(0, 7)
    src_ad = np.zeros(C.N_SOURCE_ROWS, dtype=np.int32)
    for c in range(8):
        m = cat_src == c
        src_ad[m] = ad_ids_by_cat[c][rng.integers(0, len(ad_ids_by_cat[c]), size=int(m.sum()))]
    aff_src = (user_interest[src_user] * gmat[ad_cat[src_ad]]).sum(axis=1)
    z_src = (SRC_INTERCEPT + 3.2 * aff_src + 1.1 * (ad_quality[src_ad] - 0.5) * 2
             + 0.25 * ad_tb[src_ad] + 0.2 * ad_ib[src_ad]
             + 0.3 * (ad_discount[src_ad] - 0.3)
             + 0.5 * (src_hour - 0.5) * (2 * ad_scene[src_ad] - 1))
    src_label = (rng.random(C.N_SOURCE_ROWS) < 1 / (1 + np.exp(-z_src))).astype(np.float64)

    def sample_logs(n: int) -> dict:
        u_ids = rng.integers(0, C.N_USERS, size=n)
        days = rng.integers(0, C.N_DAYS, size=n)
        hours = rng.choice(C.N_HOURS, size=n, p=hour_w)
        # 品类采样（按用户兴趣分布，向量化逆 CDF）
        pw = aff_all[u_ids] + 0.15
        cdf = np.cumsum(pw / pw.sum(axis=1, keepdims=True), axis=1)
        cat_ids = (rng.random(n)[:, None] >= cdf).sum(axis=1).clip(0, 7)
        # 品类内广告均匀采样
        ad_ids = np.zeros(n, dtype=np.int32)
        for c in range(8):
            m = cat_ids == c
            ad_ids[m] = ad_ids_by_cat[c][rng.integers(0, len(ad_ids_by_cat[c]), size=int(m.sum()))]
        # ---- 种植的真实 pCTR（全向量化）----
        a = ad_ids
        u = u_ids
        hn = hours / 23.0
        bn = bn_arr[ad_cat[a]]
        ps = u_ps[u]
        aff = (user_interest[u] * gmat[ad_cat[a]]).sum(axis=1)
        z = (CTR_INTERCEPT + 3.6 * aff + 1.3 * (1 - np.abs(ps - bn))
             + 1.4 * (ad_quality[a] - 0.5) + 1.7 * (ad_discount[a] - 0.3)
             + 1.1 * (u_act[u] - 0.5) * (2 * ad_scene[a] - 1)
             + 1.0 * (hn - 0.5) * (2 * ad_scene[a] - 1)
             + ad_tb[a] + ad_ib[a] + 0.65 * (ad_hq[a] - 0.5) * 2
             + 0.85 * (u_dev[u] - 0.5) * (ad_quality[a] - 0.5) * 2
             + 1.0 * ((ad_tb[a] > 0) & (ad_ib[a] > 0)))
        p = 1 / (1 + np.exp(-z))
        click = (rng.random(n) < p).astype(np.float64)
        cm = click == 1
        conv = np.zeros(n)
        if cm.any():
            zc = (CVR_INTERCEPT + 3.0 * ad_discount[a[cm]] - 0.8 * bn[cm]
                  + 0.8 * (ad_quality[a[cm]] - 0.5) * 2 + scene_cvr[ad_scene[a[cm]]]
                  + 0.8 * (ps[cm] - 0.4) * ad_discount[a[cm]] * 3)
            yc = (rng.random(int(cm.sum())) < 1 / (1 + np.exp(-zc))).astype(np.float64)
            conv[cm] = yc
        gmv = np.zeros(n)
        cvm = conv == 1
        if cvm.any():
            # GMV 口径：单均 GMV（元）= 客单 × (1−折扣) / 30，使 ROI 落在真实量级
            gmv[cvm] = (ad_price[a[cvm]] * (1 - ad_discount[a[cvm]]) / 30.0
                        * rng.uniform(0.9, 1.1, size=int(cvm.sum())))
        # GSP 风格的二价计费近似：支付与 pCTR、出价、客单价相关
        cost = p * 0.75 * ad_bid[a] / 1000.0 * (ad_price[a] / 100.0)
        return {
            "user_id": u_ids, "ad_id": ad_ids, "day": days, "hour": hours,
            "scene": ad_scene[ad_ids], "category": ad_cat[ad_ids],
            "click": click, "convert": conv, "cost": cost, "gmv": gmv,
        }

    train_logs = sample_logs(n_train)
    test_logs = sample_logs(n_test)

    # ---------- dataset_sha（可复现性校验）----------
    h = hashlib.sha1()
    h.update(str(seed).encode())
    for name in ("user_id", "ad_id", "click", "convert", "gmv"):
        h.update(train_logs[name].tobytes())
        h.update(test_logs[name].tobytes())
    dataset_sha = h.hexdigest()[:16]

    return {
        "users": users, "ads": ads, "merchants": merchants,
        "taxonomy": {
            "categories": [{"id": c["id"], "name": c["name"], "group": c["group"],
                            "price_band": c["price_band"]} for c in cats],
            "interest_groups": [dict(g) for g in taxonomy.INTEREST_GROUPS],
            "city_tiers": taxonomy.CITY_TIERS,
            "age_buckets": taxonomy.AGE_BUCKETS,
            "scenes": [dict(s) for s in taxonomy.SCENES],
        },
        "train_logs": train_logs, "test_logs": test_logs,
        "source_rows": {"user_id": src_user, "ad_id": src_ad,
                        "hour": src_hour, "label": src_label},
        "contents": [],
        "ad_images": ad_images,
        "ad_latents": ad_latents,
        "dataset_sha": dataset_sha,
    }
