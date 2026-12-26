"""RL 出价路由：策略查看 / 重新训练智能体。"""
import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import state
from app.api.common import require_bundle
from app.ml import rl as rl_mod

router = APIRouter()


@router.get("/api/rl/policy")
async def rl_policy():
    b, err = require_bundle()
    if err:
        return err
    return b.rl


@router.post("/api/rl/train")
async def rl_train(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    if state.STATE.build.building:
        return JSONResponse(status_code=409, content={"detail": "模型正在构建中，请稍候"})
    body = body or {}
    rng = np.random.default_rng(int(body.get("seed", b.seed * 13 + 1)))
    b.rl = rl_mod.train(b, rng,
                        episodes=body.get("episodes"),
                        target_roi=body.get("target_roi"),
                        budget=body.get("budget"))
    return b.rl
