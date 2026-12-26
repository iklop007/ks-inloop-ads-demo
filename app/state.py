"""全局状态：构建状态、bundle 发布、信息流请求缓存。

并发模型：uvicorn 单 worker 单事件循环；模型构建在后台线程执行，
完成后以一次原子赋值发布 bundle；在线学习只在事件循环内发生，
不与其他线程竞争模型参数。
"""
import threading
import time
from collections import OrderedDict

import app.config as C


class BuildState:
    """模型构建进度（后台线程写，事件循环读）。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.building = False
        self.ready = False
        self.error: str | None = None
        self.seed: int = C.SEED
        self.bundle_version = 0
        self.steps: list[dict] = []  # {name, status: pending|running|ok|error, ms}

    def begin_build(self, seed: int) -> None:
        with self.lock:
            self.building = True
            self.ready = False
            self.error = None
            self.seed = seed
            self.steps = []

    def start_step(self, name: str) -> None:
        with self.lock:
            self.steps.append({"name": name, "status": "running", "ms": 0})

    def finish_step(self, name: str, ms: float, ok: bool = True, error: str | None = None) -> None:
        with self.lock:
            for s in self.steps:
                if s["name"] == name and s["status"] == "running":
                    s["ms"] = int(ms * 1000)
                    s["status"] = "ok" if ok else "error"
                    if error:
                        s["error"] = error

    def finish_build(self, ok: bool, error: str | None = None) -> None:
        with self.lock:
            self.building = False
            self.ready = ok
            self.error = error

    def snapshot(self) -> dict:
        with self.lock:
            total = sum(s["ms"] for s in self.steps if s["ms"])
            return {
                "ready": self.ready,
                "building": self.building,
                "error": self.error,
                "seed": self.seed,
                "bundle_version": self.bundle_version,
                "build_ms": total,
                "steps": [dict(s) for s in self.steps],
            }


class OnlineState:
    """在线学习状态（仅事件循环访问）。"""

    def __init__(self) -> None:
        self.n_feedback = 0
        self.version = 0
        self.max_drift = 0.0


class GlobalState:
    def __init__(self) -> None:
        self.build = BuildState()
        self.online = OnlineState()
        self.bundle = None            # pipeline.BuildBundle | None，原子发布
        self.bundle_lock = threading.Lock()
        self.feed_cache: OrderedDict[str, dict] = OrderedDict()
        self.feed_cache_lock = threading.Lock()
        self.gen_images: OrderedDict[str, bytes] = OrderedDict()   # 生成图存储（FIFO 淘汰）
        self.gen_images_lock = threading.Lock()
        self.build_thread: threading.Thread | None = None


STATE = GlobalState()


def gen_image_put(img_id: str, data: bytes) -> None:
    with STATE.gen_images_lock:
        STATE.gen_images[img_id] = data
        while len(STATE.gen_images) > C.IMG_STORE_CAP:
            STATE.gen_images.popitem(last=False)


def gen_image_get(img_id: str) -> bytes | None:
    with STATE.gen_images_lock:
        return STATE.gen_images.get(img_id)


def get_bundle():
    """获取已就绪的 bundle；未就绪返回 None。"""
    b = STATE.bundle
    if b is None or not STATE.build.ready:
        return None
    return b


def feed_cache_put(request_id: str, entry: dict) -> None:
    with STATE.feed_cache_lock:
        STATE.feed_cache[request_id] = entry
        while len(STATE.feed_cache) > C.REQUEST_CACHE_MAX:
            STATE.feed_cache.popitem(last=False)


def feed_cache_get(request_id: str) -> dict | None:
    with STATE.feed_cache_lock:
        return STATE.feed_cache.get(request_id)


def feed_cache_clear() -> None:
    with STATE.feed_cache_lock:
        STATE.feed_cache.clear()


def now_ms() -> float:
    return time.perf_counter()
