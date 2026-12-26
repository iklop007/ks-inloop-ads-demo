"""创意文案打分：合规 × 新颖度 × 长度 × 精排预估点击率。"""
import numpy as np

from app.ml import features as F

# 广告法极限词（演示用子集）
FORBIDDEN = ["最", "第一", "国家级", "唯一", "顶级", "百分百", "100%", "绝对",
             "根治", "零风险", "全网第一", "史上", "永久"]


def compliance(text: str) -> tuple[bool, list[str]]:
    hits = [w for w in FORBIDDEN if w in text]
    return (len(hits) == 0, hits)


def novelty(text: str, bundle, category: int) -> float:
    """与同品类现有广告标题的最小余弦相似度补数。"""
    emb = F.text_embedding(text)
    others = [F.text_embedding(a["title"]) for a in bundle.ads if a["category"] == category]
    if not others:
        return 1.0
    sims = [float(np.dot(emb, o) / (np.linalg.norm(emb) * np.linalg.norm(o) + 1e-9))
            for o in others]
    return 1.0 - max(sims)


def pctr_est(text: str, bundle, category: int, n_users: int = 40) -> float:
    """用精排模型预估该文案的 pCTR：品类高亲和用户 × 品类代表广告，替换文本嵌入。"""
    esmm = bundle.ranker["model"]
    feats = bundle.feats
    cat_ads = [a for a in bundle.ads if a["category"] == category]
    if not cat_ads:
        return 0.0
    rep = sorted(cat_ads, key=lambda a: a["quality"])[len(cat_ads) // 2]
    gvec = np.array(feats["group_mat"][category])
    aff = feats["interest_mat"] @ gvec
    top_users = np.argsort(aff)[::-1][:n_users]
    u_ids = np.array(top_users)
    a_ids = np.full(n_users, rep["id"])
    x = F.rows(bundle, u_ids, a_ids, np.full(n_users, 0.5))
    emb = F.text_embedding(text)
    sl = F.GROUP_SLICES["文本嵌入"]
    x[:, sl] = emb
    pc, pv = esmm.predict(x)
    return float(pc.mean())


def score_items(items: list[dict], bundle, category: int) -> list[dict]:
    """逐条打分并排序：score = 0.5·ẑ(pctr) + 0.2·novelty + 0.2·compliance + 0.1·length_ok。"""
    pctrs = np.array([pctr_est(it["text"], bundle, category) for it in items])
    mu, sd = pctrs.mean(), max(pctrs.std(), 1e-6)
    z = (pctrs - mu) / sd
    for it, zi, p in zip(items, z, pctrs):
        comp_ok, hits = compliance(it["text"])
        nov = novelty(it["text"], bundle, category)
        length_ok = 12 <= len(it["text"]) <= 40
        it["pctr_est"] = round(float(p), 5)
        it["novelty"] = round(nov, 4)
        it["compliance"] = {"ok": comp_ok, "hits": hits}
        it["length_ok"] = bool(length_ok)
        it["score"] = round(float(0.5 * zi + 0.2 * nov + 0.2 * comp_ok + 0.1 * length_ok), 4)
    items.sort(key=lambda i: -i["score"])
    return items
