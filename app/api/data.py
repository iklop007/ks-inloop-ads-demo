"""数据路由：数据集概览 / 用户 / 广告 / 图片。"""
import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app import config as C
from app.api.common import png_response, require_bundle
from app import state

router = APIRouter()


@router.get("/api/data/summary")
async def data_summary():
    b, err = require_bundle()
    if err:
        return err
    tl, te = b.train_logs, b.test_logs
    click = np.concatenate([tl["click"], te["click"]])
    conv = np.concatenate([tl["convert"], te["convert"]])
    return {
        "users": len(b.users),
        "ads": len(b.ads),
        "merchants": len(b.merchants),
        "impressions": len(click),
        "train_rows": len(tl["click"]),
        "test_rows": len(te["click"]),
        "clicks": int(click.sum()),
        "conversions": int(conv.sum()),
        "ctr": round(float(click.mean()), 4),
        "cvr_given_click": round(float(conv[click == 1].mean()) if (click == 1).any() else 0, 4),
        "source_rows": len(b.source_rows["label"]),
        "days": C.N_DAYS,
        "dataset_sha": b.dataset_sha,
        "seed": b.seed,
    }


@router.get("/api/data/users")
async def data_users():
    b, err = require_bundle()
    if err:
        return err
    return {"items": [{k: v for k, v in u.items() if k != "taste_hidden"}
                      for u in b.users]}


@router.get("/api/data/ads")
async def data_ads(category: int | None = Query(default=None)):
    b, err = require_bundle()
    if err:
        return err
    items = []
    for a in b.ads:
        if category is not None and a["category"] != category:
            continue
        items.append({
            "id": a["id"], "title": a["title"], "merchant": a["merchant"],
            "category": a["category"], "category_name": a["category_name"],
            "price": a["price"], "discount": a["discount"],
            "bid": a["bid"], "scene": a["scene"], "scene_name": a["scene_name"],
            "quality": a["quality"],
            "image_url": f"/api/images/ad-{a['id']}.png",
            "business_tags": ["爆款" if a["promo_idx"] in (0, 3) else "常规",
                              "高亮素材" if a["highlight"] else "常规素材"],
        })
    return {"items": items}


@router.get("/api/images/{image_id}")
async def get_image(image_id: str):
    if not image_id.endswith(".png"):
        return JSONResponse(status_code=404, content={"detail": "not found"})
    key = image_id[:-4]
    b = state.STATE.bundle
    if key.startswith("ad-") and b is not None:
        try:
            ad_id = int(key[3:])
            if ad_id in b.ad_images:
                return png_response(b.ad_images[ad_id])
        except ValueError:
            pass
    data = state.gen_image_get(key)
    if data is not None:
        return png_response(data)
    return JSONResponse(status_code=404, content={"detail": "not found"})
