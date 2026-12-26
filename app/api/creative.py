"""创意组合路由：文案 × 图像 × 精排评估。"""
import uuid

import numpy as np
from fastapi import APIRouter

from app.api.common import register_generated_images, require_bundle
from app.creative import service as creative_svc
from app.ml import diffusion as diffusion_mod

router = APIRouter()


@router.post("/api/creative/generate")
async def creative_generate(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    body = body or {}
    user_id = int(body.get("user_id", 0)) % 600
    category = int(body.get("category", 0)) % 8
    price = body.get("price")
    seed = int(body.get("seed", 0))
    rng = np.random.default_rng(seed)

    # 1. 文案（远程 → 本地回退，打分排序）
    copy_items, remote_used = creative_svc.make_copy(b, category, "live", rng, price=price)

    # 2. 图像（扩散模型生成 2 张品类背景，携带潜在图案供特征提取）
    uid = uuid.uuid4().hex[:6]
    gen_items = []
    for i in range(2):
        item = diffusion_mod.generate_images(b, category, 1, seed=seed * 7 + i)[0]
        item["id"] = f"gen-{uid}-{i}"
        item["_latent"] = item["latent"]
        gen_items.append(item)
    register_generated_images(gen_items)

    # 3. 组合评估（精排模型逐组合打分）
    ev = creative_svc.evaluate_combos(b, user_id, category, copy_items, gen_items)

    images = [{"id": g["id"], "url": g["image_url"], "category": category}
              for g in gen_items]
    return {
        "copy": copy_items,
        "images": images,
        "combos": ev["combos"],
        "best": ev["best"],
        "ranking": ev["combos"],
        "remote_used": remote_used,
        "base_bid": ev["base_bid"],
    }
