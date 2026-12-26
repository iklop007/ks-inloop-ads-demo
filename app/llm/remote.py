"""远程大模型插槽：OpenAI 兼容 /chat/completions。

生产对齐：设置 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 环境变量即启用；
任何异常自动回退本地引擎，保证 Demo 零依赖可跑。
"""
import json
import os
import urllib.request

from app.data import taxonomy


def is_configured() -> bool:
    return bool(os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"))


def generate(category: int, style: str, product: str | None = None, n: int = 3) -> list[str]:
    """调用远程 LLM 生成 n 条文案；失败抛异常（由调用方回退本地）。"""
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    key = os.environ["LLM_API_KEY"]
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    cat_name = taxonomy.category_name(category)
    prompt = (f"你是快手直播电商的资深创意文案。为品类「{cat_name}」写 {n} 条"
              f"{'直播间口播' if style == 'live' else '短视频' if style == 'short' else '品牌向'}文案"
              f"{'，产品：' + product if product else ''}。每条 15~35 字，口语化、有网感，"
              "不使用广告法违禁词，直接输出文案，每条一行。")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
    }).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    lines = [c.strip() for c in
             data["choices"][0]["message"]["content"].strip().split("\n") if c.strip()]
    return lines[:n] or [data["choices"][0]["message"]["content"].strip()]
