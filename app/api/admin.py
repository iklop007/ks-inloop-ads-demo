"""管理路由：重训全部模型。"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import pipeline, state

router = APIRouter()


@router.post("/api/admin/retrain")
async def retrain(body: dict | None = None):
    seed = (body or {}).get("seed")
    if state.STATE.build.building:
        return JSONResponse(status_code=409, content={"detail": "模型正在构建中，请稍候"})
    if not pipeline.start_build(seed):
        return JSONResponse(status_code=409, content={"detail": "模型正在构建中，请稍候"})
    return {"accepted": True}
