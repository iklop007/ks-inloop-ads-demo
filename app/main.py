"""FastAPI 入口：lifespan 启动后台构建，注册全部路由，托管前端静态文件。

启动即监听（~1s），模型在后台构建，前端轮询 /api/status 展示进度。
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fastapi.staticfiles import StaticFiles

from app import config as C
from app import pipeline, state


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.start_build(C.SEED)
    yield


app = FastAPI(title="快手内循环广告算法全景 Demo", lifespan=lifespan)


@app.get("/api/status")
async def api_status():
    s = state.STATE.build.snapshot()
    s["online"] = {"n_feedback": state.STATE.online.n_feedback,
                   "version": state.STATE.online.version}
    return s


# ---------- 业务路由 ----------
from app.api import admin, data, feed, model, transfer, graph, rl, games, llm, diffusion, creative, multimodal, analytics  # noqa: E402

app.include_router(admin.router)
app.include_router(data.router)
app.include_router(feed.router)
app.include_router(model.router)
app.include_router(transfer.router)
app.include_router(graph.router)
app.include_router(rl.router)
app.include_router(games.router)
app.include_router(llm.router)
app.include_router(diffusion.router)
app.include_router(creative.router)
app.include_router(multimodal.router)
app.include_router(analytics.router)

# ---------- 静态资源（最后挂载，/ 由 html=True 命中 index.html）----------
app.mount("/static", StaticFiles(directory="web"), name="static")
app.mount("/", StaticFiles(directory="web", html=True), name="web")
