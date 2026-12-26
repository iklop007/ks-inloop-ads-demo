"""数据分析路由。"""
from fastapi import APIRouter

from app.analytics import service as analytics_svc
from app.api.common import require_bundle

router = APIRouter()


@router.get("/api/analytics/overview")
async def analytics_overview():
    b, err = require_bundle()
    if err:
        return err
    return analytics_svc.overview(b)


@router.get("/api/analytics/opportunities")
async def analytics_opportunities():
    b, err = require_bundle()
    if err:
        return err
    return analytics_svc.opportunities(b)
