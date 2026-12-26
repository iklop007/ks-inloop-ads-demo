"""精排模型路由：指标 / 在线参数重置。"""
from fastapi import APIRouter

from app import state
from app.api.common import require_bundle

router = APIRouter()


@router.get("/api/model/metrics")
async def model_metrics():
    b, err = require_bundle()
    if err:
        return err
    rk = {k: v for k, v in b.ranker.items() if k != "model" and k != "snapshot"}
    rk["online"] = {"n_feedback": state.STATE.online.n_feedback,
                    "version": state.STATE.online.version,
                    "max_drift": state.STATE.online.max_drift}
    return rk


@router.post("/api/model/reset-online")
async def reset_online():
    b, err = require_bundle()
    if err:
        return err
    b.ranker["model"].restore(b.ranker["snapshot"])
    state.STATE.online.n_feedback = 0
    state.STATE.online.max_drift = 0.0
    return {"ok": True, "n_feedback": 0, "version": state.STATE.online.version,
            "restored_from": "offline_snapshot"}
