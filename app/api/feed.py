"""信息流与精排路由：请求 → 排序打分 → 用户反馈 → 在线学习。

这是精排模型"持续迭代"的在线闭环：用户在 Demo 信息流上的每一次点击，
都会触发一次真实 SGD 更新（点击广告正样本、其余负样本），权重变化、
pCTR 变化、排序变化全部返回给前端展示。
"""
import datetime
import uuid

import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import config as C
from app import state
from app.api.common import require_bundle
from app.ml import features as F
from app.ml import ranker as R

router = APIRouter()

GROUP_ORDER = ["用户特征", "广告与上下文", "文本嵌入", "图像特征", "图嵌入", "交叉特征", "常数(bias)"]


def _candidate_ads(bundle, user_id: int, n: int) -> np.ndarray:
    """按用户兴趣分布召回候选广告（兴趣高的品类曝光更多）。"""
    feats = bundle.feats
    rng = np.random.default_rng(int.from_bytes(uuid.uuid4().bytes[:8], "big"))
    pw = feats["interest_mat"][user_id] @ feats["group_mat"].T + 0.15
    pw = pw / pw.sum()
    cat_ids = rng.choice(8, size=n * 2, p=pw)
    ad_ids = []
    for cat in cat_ids:
        cands = [a["id"] for a in bundle.ads if a["category"] == cat]
        ad_ids.append(int(rng.choice(cands)))
        if len(ad_ids) >= n:
            break
    return np.array(ad_ids[:n])


def _score(bundle, x: np.ndarray):
    """原始 logits → 校准后 pCTR/pCVR（1-D 数组）。"""
    zc, zv = bundle.ranker["model"].logits(x)
    return (R.calibrated_pctr(bundle.ranker, zc).ravel(),
            R.calibrated_pcvr(bundle.ranker, zv).ravel(), zc.ravel())


def _explain_item(bundle, x_row: np.ndarray, pctr: float, z: float) -> dict:
    esmm = bundle.ranker["model"]
    contrib = esmm.explain(x_row[None, :])[0]
    groups = []
    for name in GROUP_ORDER:
        sl = F.GROUP_SLICES[name]
        groups.append({"key": name, "contrib": round(float(contrib[sl].sum()), 5)})
    top_idx = np.argsort(np.abs(contrib[:-1]))[::-1][:5]
    top = [{"name": bundle.ranker["feature_names"][int(i)],
            "contrib": round(float(contrib[int(i)]), 5)} for i in top_idx]
    bias = round(float(contrib[-1]), 5)
    return {"groups": groups, "top": top, "bias": bias,
            "logit": round(float(z), 5), "pctr": round(float(pctr), 5)}


@router.post("/api/feed/request")
async def feed_request(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    body = body or {}
    user_id = int(body.get("user_id", 0)) % C.N_USERS
    hour = float(body.get("hour", datetime.datetime.now().hour))
    n = min(int(body.get("n", C.FEED_N)), 12)
    hour_norm = min(max(hour, 0), 23) / 23.0

    ad_ids = _candidate_ads(b, user_id, C.FEED_CANDIDATE_POOL)
    x = F.rows(b, np.full(len(ad_ids), user_id), ad_ids, np.full(len(ad_ids), hour_norm))
    pc, pv, _ = _score(b, x)
    bids = np.array([a["bid"] for a in b.ads])[ad_ids]
    ecpm = bids * pc * 1000.0
    order = np.argsort(-ecpm)[:n]
    top_ids = ad_ids[order]

    x_top = F.rows(b, np.full(n, user_id), top_ids, np.full(n, hour_norm))
    pc_top, pv_top, zc_top = _score(b, x_top)
    bids_top = bids[order]
    ecpm_top = bids_top * pc_top * 1000.0

    request_id = uuid.uuid4().hex[:10]
    items = []
    for rank in range(n):
        a = b.ads[int(top_ids[rank])]
        items.append({
            "ad_id": a["id"],
            "title": a["title"],
            "image_url": f"/api/images/ad-{a['id']}.png",
            "category": a["category"], "category_name": a["category_name"],
            "price": a["price"], "discount": a["discount"],
            "bid": a["bid"], "scene": a["scene"], "scene_name": a["scene_name"],
            "pctr": round(float(pc_top[rank]), 5),
            "pcvr": round(float(pv_top[rank]), 5),
            "ecpm": round(float(ecpm_top[rank]), 3),
            "rank": rank + 1,
            "explain": _explain_item(b, x_top[rank], pc_top[rank], zc_top[rank]),
        })
    state.feed_cache_put(request_id, {
        "bundle_version": state.STATE.build.bundle_version,
        "user_id": user_id,
        "hour": hour_norm,
        "ad_ids": top_ids,
        "x": x_top,
        "state": "open",
    })
    return {
        "request_id": request_id,
        "bundle_version": state.STATE.build.bundle_version,
        "user": {"id": user_id, **{k: v for k, v in b.users[user_id].items() if k != "id"}},
        "hour": hour,
        "items": items,
    }


@router.post("/api/feed/feedback")
async def feed_feedback(body: dict | None = None):
    b, err = require_bundle()
    if err:
        return err
    body = body or {}
    request_id = str(body.get("request_id", ""))
    ad_id = int(body.get("ad_id", -1))
    action = str(body.get("action", "click"))
    entry = state.feed_cache_get(request_id)
    if entry is None:
        return JSONResponse(status_code=409, content={"detail": "请求已过期（可能模型已重训），请刷新信息流"})
    if entry["bundle_version"] != state.STATE.build.bundle_version:
        return JSONResponse(status_code=409, content={"detail": "模型已重训，请刷新信息流"})
    if entry["state"] != "open" and action != "convert":
        return JSONResponse(status_code=409, content={"detail": f"该信息流已处理（状态：{entry['state']}）"})
    if action == "convert" and entry["state"] != "clicked":
        return JSONResponse(status_code=409, content={"detail": "请先点击广告再下单"})

    ad_ids = entry["ad_ids"]
    idx = np.where(ad_ids == ad_id)[0]
    if len(idx) == 0:
        return JSONResponse(status_code=409, content={"detail": "广告不在该信息流中"})
    idx = int(idx[0])

    esmm = b.ranker["model"]
    x = entry["x"]
    before_pc, before_pv, _ = _score(b, x)

    # 在线更新采用逐样本 SGD：点击只对该样本做正更新（该广告 pCTR 必然上升、
    # 且升幅最大——h2 自相关恒大于互相关）；跳过则全屏做负更新；下单同时
    # 强化点击与转化两个塔。
    if action == "click":
        x_up = x[[idx]]
        y_ctr = np.array([1.0])
        y_cvr = before_pv[[idx]]
        lr = C.ONLINE_LR
        entry["state"] = "clicked"
        entry["clicked_idx"] = idx
    elif action == "convert":
        x_up = x[[idx]]
        y_ctr = np.array([1.0])
        y_cvr = np.array([1.0])
        lr = C.ONLINE_LR * 0.5
        entry["state"] = "done"
    else:  # skip
        x_up = x
        y_ctr = np.zeros(len(ad_ids))
        y_cvr = before_pv.copy()       # 无转化信号：CVR 伪标签=当前预测
        lr = C.ONLINE_LR_SKIP
        entry["state"] = "done"

    drift = esmm.online_step(x_up, y_ctr, y_cvr, lr)
    state.STATE.online.n_feedback += 1
    state.STATE.online.version += 1
    state.STATE.online.max_drift = max(state.STATE.online.max_drift, round(float(drift), 6))

    after_pc, after_pv, _ = _score(b, x)
    before_rank = np.argsort(-before_pc)
    after_rank = np.argsort(-after_pc)
    order_changed = bool(np.any(before_rank != after_rank))

    return {
        "ok": True,
        "state": entry["state"],
        "online": {"n_feedback": state.STATE.online.n_feedback,
                   "version": state.STATE.online.version},
        "weight_delta_norm": round(float(drift), 6),
        "before": [{"ad_id": int(a), "pctr": round(float(p), 5), "pcvr": round(float(v), 5),
                    "rank": int(r + 1)}
                   for r, (a, p, v) in enumerate(
                       zip(ad_ids[np.argsort(-before_pc)],
                           np.sort(before_pc)[::-1], np.sort(before_pv)[::-1]))],
        "after": [{"ad_id": int(a), "pctr": round(float(p), 5), "pcvr": round(float(v), 5),
                   "rank": int(r + 1)}
                  for r, (a, p, v) in enumerate(
                      zip(ad_ids[np.argsort(-after_pc)],
                          np.sort(after_pc)[::-1], np.sort(after_pv)[::-1]))],
        "delta_pctr": round(float(after_pc[idx] - before_pc[idx]), 5),
        "delta_pcvr": round(float(after_pv[idx] - before_pv[idx]), 5),
        "order_changed": order_changed,
    }
