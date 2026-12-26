"""多模态对照实验路由。"""
from fastapi import APIRouter

from app.api.common import require_bundle

router = APIRouter()


@router.get("/api/multimodal/results")
async def multimodal_results():
    b, err = require_bundle()
    if err:
        return err
    return b.multimodal
