"""博弈论路由：GSP 拍卖 / 生态博弈。"""
from fastapi import APIRouter

from app.api.common import require_bundle
from app.games import auction, ecosystem

router = APIRouter()

DEFAULT_BIDDERS = [
    {"name": "广告主A", "value": 30, "bid": 35},
    {"name": "广告主B", "value": 28, "bid": 29},
    {"name": "广告主C", "value": 25, "bid": 26},
    {"name": "广告主D", "value": 22, "bid": 20},
    {"name": "广告主E", "value": 20, "bid": 25},
    {"name": "广告主F", "value": 15, "bid": 10},
]


@router.post("/api/games/gsp")
async def games_gsp(body: dict | None = None):
    require_bundle()
    body = body or {}
    bidders = body.get("bidders") or DEFAULT_BIDDERS
    reserve = float(body.get("reserve", 3.0))
    return auction.solve_gsp(bidders, reserve=reserve)


@router.post("/api/games/ecosystem")
async def games_ecosystem(body: dict | None = None):
    require_bundle()
    return ecosystem.solve((body or {}).get("params"))
