"""槽位模板生成（LLM 引擎的模板分支）：品类 × 风格 × 槽位词库。"""
import numpy as np

from app.data import text as textbank
from app.data import taxonomy


def fill(bundle, category: int, style: str, rng: np.random.Generator,
         product: str | None = None, price: str | None = None, n: int = 3) -> list[str]:
    templates = textbank.COPY_TEMPLATES.get(style, textbank.COPY_TEMPLATES["live"])
    promo, products, points = textbank.TITLE_BANK[category]
    cat = taxonomy.CATEGORIES[category]
    price_text = price or {"低": "9块9", "中": "99元", "高": "999元"}[cat["price_band"]]
    brand = rng.choice(["老铁严选", "源头直供", "官方旗舰", "甄品小铺"])
    outs = []
    for _ in range(n):
        t = templates[int(rng.integers(0, len(templates)))]
        p = product or str(rng.choice(products))
        pt = str(rng.choice(points))
        outs.append(t.format(product=p, price=price_text, point=pt, brand=brand))
    return outs
