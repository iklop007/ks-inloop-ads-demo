"""Diffusion 创意背景生成路由。"""
import uuid

from fastapi import APIRouter

from app.api.common import register_generated_images, require_bundle
from app.ml import diffusion as diffusion_mod

router = APIRouter()


@router.post("/api/diffusion/generate")
async def diffusion_generate(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    body = body or {}
    category = int(body.get("category", 0)) % 8
    n = min(int(body.get("n", 4)), 8)
    seed = int(body.get("seed", 0))
    trace = bool(body.get("trace", False))
    items = diffusion_mod.generate_images(b, category, n, seed=seed, trace=trace)
    uid = uuid.uuid4().hex[:6]
    for i, item in enumerate(items):
        item["id"] = f"gen-{uid}-{i}"
    register_generated_images(items)
    d = b.diffusion
    return {
        "items": items,
        "sampler": {"T": d["T"], "steps": d["T"], "schedule": d["schedule"]},
        "train": {"steps": d["steps"], "dataset": d["dataset"],
                  "loss_start": d["loss_start"], "loss_end": d["loss_end"],
                  "loss_curve": d["loss_curve"], "time_ms": d["time_ms"]},
    }
