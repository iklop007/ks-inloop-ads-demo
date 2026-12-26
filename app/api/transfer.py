"""迁移学习路由：查看结果 / 重跑实验。"""
import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import state
from app.api.common import require_bundle
from app.ml import transfer as transfer_mod

router = APIRouter()


@router.get("/api/transfer/results")
async def transfer_results():
    b, err = require_bundle()
    if err:
        return err
    return b.transfer


@router.post("/api/transfer/run")
async def transfer_run(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    if state.STATE.build.building:
        return JSONResponse(status_code=409, content={"detail": "模型正在构建中，请稍候"})
    rng = np.random.default_rng(int((body or {}).get("seed", b.seed)))
    b.transfer = transfer_mod.run(b, rng)
    return b.transfer
