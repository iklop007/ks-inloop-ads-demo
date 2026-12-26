"""LLM 创意文案路由。"""
import numpy as np
from fastapi import APIRouter

from app.api.common import require_bundle
from app.llm import engine as llm_engine, scoring, templates

router = APIRouter()


@router.post("/api/llm/copy")
async def llm_copy(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    body = body or {}
    category = int(body.get("category", 0)) % 8
    style = str(body.get("style", "live"))
    n = min(int(body.get("n", 3)), 6)
    product = body.get("product")
    price = body.get("price")
    rng = np.random.default_rng(int(body.get("seed", 0)))

    items = []
    remote_used = False
    try:
        from app.llm import remote
        if remote.is_configured():
            texts = remote.generate(category, style, product=product, n=n)
            items = [{"text": t, "source": "remote"} for t in texts]
            remote_used = True
    except Exception:
        pass
    if not items:
        n_markov = max(1, n - 1)
        texts = llm_engine.generate_text(b.llm, category, style, rng, n=n_markov)
        items = [{"text": t, "source": "markov"} for t in texts]
        items += [{"text": t, "source": "template"} for t in
                  templates.fill(b, category, style, rng, product=product, price=price, n=n - n_markov)]
    scoring.score_items(items, b, category)
    corpus = dict(b.llm["corpus"])
    return {
        "engine": "remote-llm" if remote_used else "local-markov+template",
        "remote": remote_used,
        "category": category,
        "style": style,
        "items": items,
        "corpus": corpus,
    }
