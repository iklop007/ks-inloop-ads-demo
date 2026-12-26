"""图学习路由：概览（含可视化坐标）/ 相似检索。"""
import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app import config as C
from app.api.common import require_bundle
from app.ml.graph import similar_index

router = APIRouter()


@router.get("/api/graph/overview")
async def graph_overview():
    b, err = require_bundle()
    if err:
        return err
    stats = dict(b.graph_stats)
    # 相似索引（用户/广告各自的余弦相似矩阵）
    idx_u = similar_index(b.graph_user_emb)
    idx_a = similar_index(b.graph_ad_emb)
    stats["similar_index_ready"] = True
    # 可视化：PCA 降维取 120 个节点（60 用户 + 60 广告）
    nodes, edges = _viz(b)
    return {"stats": stats, "ablation": b.ranker["ablation_graph"],
            "rank_auc": b.ranker["auc"],
            "viz": {"nodes": nodes, "edges": edges},
            "_idx_u": _to_list(idx_u), "_idx_a": _to_list(idx_a)}


def _to_list(m: np.ndarray):
    return [row.tolist() for row in m]


def _viz(b) -> tuple[list, list]:
    rng = np.random.default_rng(7)
    u_pick = rng.choice(C.N_USERS, 60, replace=False)
    a_pick = rng.choice(C.N_ADS, 60, replace=False)
    U = b.graph_user_emb[u_pick]
    A = b.graph_ad_emb[a_pick]
    X = np.concatenate([U, A])
    # 简单 PCA
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:2].T
    s = max(np.abs(coords).max(), 1e-9)
    coords = coords / s * 100
    nodes = []
    for i, u in enumerate(u_pick):
        usr = b.users[int(u)]
        nodes.append({"id": f"u{int(u)}", "type": "user", "x": round(float(coords[i, 0]), 1),
                      "y": round(float(coords[i, 1]), 1), "label": usr["name"],
                      "group": usr["top_interests"][0]})
    for i, a in enumerate(a_pick):
        ad = b.ads[int(a)]
        nodes.append({"id": f"a{int(a)}", "type": "ad", "x": round(float(coords[60 + i, 0]), 1),
                      "y": round(float(coords[60 + i, 1]), 1), "label": ad["title"][:8],
                      "group": ad["category_name"]})
    edges = []
    tl = b.train_logs
    click_mask = tl["click"] == 1
    seen = set()
    picked_u = set(int(u) for u in u_pick)
    picked_a = set(int(a) for a in a_pick)
    for u, a in zip(tl["user_id"][click_mask], tl["ad_id"][click_mask]):
        if int(u) in picked_u and int(a) in picked_a and (int(u), int(a)) not in seen:
            seen.add((int(u), int(a)))
            edges.append([f"u{int(u)}", f"a{int(a)}", 1])
        if len(edges) >= 400:
            break
    return nodes, edges


@router.get("/api/graph/similar")
async def graph_similar(type: str = Query(...), id: int = Query(...), k: int = Query(default=5)):
    b, err = require_bundle()
    if err:
        return err
    if type == "user":
        idx = similar_index(b.graph_user_emb)
        if not (0 <= id < C.N_USERS):
            return JSONResponse(status_code=404, content={"detail": "用户不存在"})
        sims = idx[id]
        sims[id] = -1
        top = np.argsort(sims)[::-1][:k]
        query = b.users[id]["name"]
        similar = [{"id": int(i), "label": b.users[int(i)]["name"],
                    "cosine": round(float(sims[i]), 4)} for i in top]
        # 该用户可能点击的广告（图嵌入点积 top-k）
        ad_scores = b.graph_user_emb[id] @ b.graph_ad_emb.T
        ad_top = np.argsort(ad_scores)[::-1][:k]
        related = [{"id": int(i), "title": b.ads[int(i)]["title"],
                    "cosine": round(float(ad_scores[i]), 4)} for i in ad_top]
    elif type == "ad":
        idx = similar_index(b.graph_ad_emb)
        if not (0 <= id < C.N_ADS):
            return JSONResponse(status_code=404, content={"detail": "广告不存在"})
        sims = idx[id]
        sims[id] = -1
        top = np.argsort(sims)[::-1][:k]
        query = b.ads[id]["title"]
        similar = [{"id": int(i), "label": b.ads[int(i)]["title"],
                    "cosine": round(float(sims[i]), 4)} for i in top]
        usr_scores = b.graph_ad_emb[id] @ b.graph_user_emb.T
        usr_top = np.argsort(usr_scores)[::-1][:k]
        related = [{"id": int(i), "label": b.users[int(i)]["name"],
                    "cosine": round(float(usr_scores[i]), 4)} for i in usr_top]
    else:
        return JSONResponse(status_code=400, content={"detail": "type 必须为 user 或 ad"})
    return {"query": query, "similar": similar, "related": related}
