"""创意组合服务：文案 × 图像 的组合生成与精排评估（多模态落地方案）。"""
import numpy as np

from app.llm import engine as llm_engine, scoring, templates
from app.ml import features as F


def warmup(bundle, rng) -> None:
    """预热：校验引擎与精排模型可用。"""
    assert bundle.llm and bundle.diffusion and bundle.ranker


def make_copy(bundle, category: int, style: str, rng: np.random.Generator,
              price: str | None = None) -> tuple[list[dict], bool]:
    """生成 3 条候选文案并打分：远程 → 本地回退；本地 = markov + 模板。"""
    copy_items = []
    remote_used = False
    try:
        from app.llm import remote
        if remote.is_configured():
            texts = remote.generate(category, style, n=3)
            copy_items = [{"text": t, "source": "remote"} for t in texts]
            remote_used = True
    except Exception:
        remote_used = False
    if not copy_items:
        markov_texts = llm_engine.generate_text(bundle.llm, category, style, rng, n=2)
        template_texts = templates.fill(bundle, category, style, rng, price=price, n=1)
        copy_items = [{"text": t, "source": "markov"} for t in markov_texts]
        copy_items += [{"text": t, "source": "template"} for t in template_texts]
    scoring.score_items(copy_items, bundle, category)
    return copy_items, remote_used


def evaluate_combos(bundle, user_id: int, category: int, copy_items: list[dict],
                    images: list[dict]) -> dict:
    """逐组合（文案 × 图像）用精排模型评估 pCTR/pCVR/eCPM。

    在品类高亲和用户池（目标用户 + 39 位同品类高亲和用户）上评估：
    单用户评估对生成式 OOD 文案会过拟合出极端预测，用户池均值更稳健。"""
    esmm = bundle.ranker["model"]
    feats = bundle.feats
    cat_ads = [a for a in bundle.ads if a["category"] == category]
    rep = sorted(cat_ads, key=lambda a: a["quality"])[len(cat_ads) // 2]
    gvec = np.array(feats["group_mat"][category])
    aff = feats["interest_mat"] @ gvec
    pool = list(np.argsort(aff)[::-1][:40])
    if user_id not in pool:
        pool[0] = user_id
    u_ids = np.array(pool)
    combos = []
    for ci, item in enumerate(copy_items[:3]):
        for ii, img in enumerate(images):
            x = F.rows(bundle, u_ids, np.full(len(u_ids), rep["id"]),
                       np.full(len(u_ids), 0.5))
            x[:, F.GROUP_SLICES["文本嵌入"]] = F.text_embedding(item["text"])
            x[:, F.GROUP_SLICES["图像特征"]] = F.image_features(np.asarray(img["_latent"]))
            pc, pv = esmm.predict(x)
            combos.append({
                "copy_idx": ci, "image_idx": ii,
                "pctr": round(float(pc.mean()), 5),
                "pcvr": round(float(pv.mean()), 5),
                "ecpm": round(float(rep["bid"] * pc.mean() * 1000), 2),
            })
    combos.sort(key=lambda c: -c["pctr"])
    return {"combos": combos, "best": combos[0], "base_bid": rep["bid"]}
