"""API 公共工具：bundle 获取、生成图登记。"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

from app import state


def require_bundle():
    """未就绪返回 (None, JSONResponse)；就绪返回 (bundle, None)。"""
    b = state.get_bundle()
    if b is None:
        st = state.STATE.build
        step = next((s["name"] for s in st.snapshot()["steps"] if s["status"] == "running"), "")
        return None, JSONResponse(status_code=503, content={"detail": "模型初始化中", "step": step})
    return b, None


def register_generated_images(items: list[dict]) -> None:
    """把生成图登记进内存图库并回填 URL。"""
    for item in items:
        iid = item["id"]
        state.gen_image_put(iid, item["png"])
        item["image_url"] = f"/api/images/{iid}.png"
        item.pop("png", None)
        if "latent" in item:
            item.pop("latent", None)
        if "frames" in item:
            frames = item.pop("frames")
            item["frames_urls"] = []
            for t, fbytes in frames:
                fid = f"{iid}-t{t}"
                state.gen_image_put(fid, fbytes)
                item["frames_urls"].append({"t": t, "url": f"/api/images/{fid}.png"})


def png_response(data: bytes) -> Response:
    return Response(content=data, media_type="image/png")
