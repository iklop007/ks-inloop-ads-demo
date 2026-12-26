"""数据分析：全景指标 / 漏斗 / 趋势，以及 5 类业务机会发现器。

业务含义（JD 第 3 条）：通过数据分析挖掘业务潜在机会，面向流量投放侧
与广告主优化侧给出可行动的算法建议。
"""
import numpy as np

from app import config as C
from app.data import taxonomy


def _all_logs(bundle) -> dict:
    tr, te = bundle.train_logs, bundle.test_logs
    return {k: np.concatenate([tr[k], te[k]]) for k in tr}


def overview(bundle) -> dict:
    L = _all_logs(bundle)
    click, conv, cost, gmv = L["click"], L["convert"], L["cost"], L["gmv"]
    imps = len(click)
    clicks = int(click.sum())
    convs = int(conv.sum())
    spend = float(cost.sum())
    gmv_total = float(gmv.sum())
    kpis = {
        "impressions": imps,
        "clicks": clicks,
        "ctr": round(clicks / imps, 4),
        "conversions": convs,
        "cvr": round(convs / max(clicks, 1), 4),
        "gmv": round(gmv_total, 1),
        "spend": round(spend, 1),
        "roi": round(gmv_total / max(spend, 1e-9), 2),
        "ecpm": round(spend * 1000 / imps, 2),
    }
    daily = []
    for d in range(C.N_DAYS):
        m = L["day"] == d
        c = click[m]
        daily.append({
            "day": d + 1,
            "impressions": int(m.sum()),
            "ctr": round(float(c.mean()), 4),
            "gmv": round(float(gmv[m].sum()), 1),
            "ecpm": round(float(cost[m].sum() * 1000 / max(m.sum(), 1)), 2),
        })
    by_category = []
    for cat in taxonomy.CATEGORIES:
        m = L["category"] == cat["id"]
        c = click[m]
        cv = conv[m]
        by_category.append({
            "category": cat["name"],
            "impressions": int(m.sum()),
            "ctr": round(float(c.mean()) if m.any() else 0, 4),
            "cvr": round(float(cv[c == 1].mean()) if (c == 1).any() else 0, 4),
            "gmv": round(float(gmv[m].sum()), 1),
            "ecpm": round(float(cost[m].sum() * 1000 / max(m.sum(), 1)), 2),
        })
    by_hour = []
    for h in range(24):
        m = L["hour"] == h
        by_hour.append({
            "hour": h,
            "impressions": int(m.sum()),
            "ctr": round(float(click[m].mean()) if m.any() else 0, 4),
        })
    by_scene = []
    for s in taxonomy.SCENES:
        m = L["scene"] == s["id"]
        c = click[m]
        by_scene.append({
            "scene": s["name"],
            "impressions": int(m.sum()),
            "ctr": round(float(c.mean()) if m.any() else 0, 4),
            "cvr": round(float(conv[m][c == 1].mean()) if (c == 1).any() else 0, 4),
        })
    funnel = [
        {"stage": "曝光", "count": imps, "rate": None},
        {"stage": "点击", "count": clicks, "rate": round(clicks / imps, 4)},
        {"stage": "下单", "count": convs, "rate": round(convs / max(clicks, 1), 4)},
    ]
    return {"kpis": kpis, "daily": daily, "by_category": by_category,
            "by_hour": by_hour, "by_scene": by_scene, "funnel": funnel}


def _segment_ctr(L) -> dict:
    """品类 × 价格带 分段的 CTR（机会发现器证据）。"""
    price = np.array([a["price"] for a in L["ads"]])[L["ad_id"]]
    band_of = np.zeros(len(price), dtype=int)
    band_of[price >= 200] = 2
    band_of[(price >= 50) & (price < 200)] = 1
    result = {}
    for cat in range(8):
        for b in range(3):
            m = (L["category"] == cat) & (band_of == b)
            result[(cat, b)] = {
                "impressions": int(m.sum()),
                "ctr": round(float(L["click"][m].mean()) if m.any() else 0, 4),
                "bid": round(float(np.array([a["bid"] for a in L["ads"]])[L["ad_id"][m]].mean())
                             if m.any() else 0, 2),
                "gmv": round(float(L["gmv"][m].sum()), 1),
            }
    return result


def opportunities(bundle) -> dict:
    L = _all_logs(bundle)
    L["ads"] = bundle.ads
    findings = []

    # 1) 低 CTR × 高 bid 分段 → 生成式创意机会
    seg = _segment_ctr(L)
    cat_mean = {}
    for cat in range(8):
        ctrs = [seg[(cat, b)]["ctr"] for b in range(3) if seg[(cat, b)]["impressions"] > 500]
        cat_mean[cat] = np.mean(ctrs) if ctrs else 0.02
    bid_mean = float(np.mean([a["bid"] for a in bundle.ads]))
    cands = []
    for (cat, b), s in seg.items():
        if s["impressions"] < 500:
            continue
        if s["ctr"] < 0.9 * cat_mean[cat] and s["bid"] > 1.0 * bid_mean:
            cands.append((s["gmv"], cat, b, s))
    for gmv_stake, cat, b, s in sorted(cands, reverse=True)[:2]:
        findings.append({
            "id": f"low_ctr_high_bid-{cat}-{b}",
            "kind": "low_ctr_high_bid",
            "title": f"{taxonomy.category_name(cat)}·{['低价', '中价', '高价'][b]}位带：高投放低点击",
            "segment": f"{taxonomy.category_name(cat)} / {'低价' if b==0 else '中价' if b==1 else '高价'}",
            "severity": "高",
            "evidence": f"分段 CTR {s['ctr']*100:.2f}%（品类均值 {cat_mean[cat]*100:.2f}%），"
                        f"平均出价 {s['bid']} 元（全局均值 {bid_mean:.0f} 元）",
            "recommendation": "用生成式创意重做该品类文案与素材，点击率提升空间最大",
            "action": {"tab": "生成式创意", "label": "去生成创意", "prefill": {"category": cat}},
        })

    # 2) 高 CVR × 低曝光份额 → 提价放量
    total_imps = len(L["click"])
    for cat in taxonomy.CATEGORIES:
        m = L["category"] == cat["id"]
        c = L["click"][m]
        cv = L["convert"][m]
        if m.sum() < 500:
            continue
        cvr_c = float(cv[c == 1].mean()) if (c == 1).any() else 0
        share = m.sum() / total_imps
        if cvr_c > 1.08 * (L["convert"][L["click"] == 1].mean()) and share < 0.105:
            est = float(L["gmv"][m].sum()) / max(share, 1e-9) * 0.15
            findings.append({
                "id": f"high_cvr_low_share-{cat['id']}",
                "kind": "high_cvr_low_share",
                "title": f"{cat['name']}：转化强但曝光不足",
                "segment": cat["name"],
                "severity": "中",
                "evidence": f"CVR {cvr_c*100:.1f}%（全局 {(L['convert'][L['click']==1].mean())*100:.1f}%），"
                            f"曝光份额仅 {share*100:.1f}%",
                "recommendation": "该品类建议出价上调 10%~20% 放量，预计 GMV +15%",
                "action": {"tab": "智能出价RL", "label": "看智能出价", "prefill": {}},
            })

    # 3) 时段缺口：高 eCPM 低曝光
    hour_imps = np.array([(L["hour"] == h).sum() for h in range(24)])
    hour_ecpm = np.array([float(L["cost"][L["hour"] == h].sum() * 1000 / max((L["hour"] == h).sum(), 1))
                          for h in range(24)])
    med = np.median(hour_imps)
    peak_hours = [h for h in range(24) if hour_ecpm[h] > 1.15 * hour_ecpm.mean()
                  and hour_imps[h] < med]
    if peak_hours:
        hs = [str(h) for h in peak_hours[:4]]
        findings.append({
            "id": "hour_gap",
            "kind": "hour_gap",
            "title": f"{'、'.join(hs)} 点：转化高峰但预算未打满",
            "segment": "时段",
            "severity": "中",
            "evidence": f"这些时段 eCPM 高于均值 15%+，但曝光低于中位数 {med:.0f}",
            "recommendation": "对高 eCPM 时段定向加投预算，吃满转化红利",
            "action": {"tab": "数据与洞察", "label": "看时段曲线", "prefill": {}},
        })

    # 4) 场景缺口：直播间 vs 短视频
    if len(L["scene"]) > 0:
        sc = []
        for s in taxonomy.SCENES:
            m = L["scene"] == s["id"]
            c = L["click"][m]
            cv = L["convert"][m]
            sc.append({
                "name": s["name"], "share": m.sum() / total_imps,
                "cvr": float(cv[c == 1].mean()) if (c == 1).any() else 0,
            })
        if sc[1]["cvr"] > sc[0]["cvr"] * 1.3 and sc[1]["share"] < sc[0]["share"]:
            findings.append({
                "id": "scene_gap",
                "kind": "scene_gap",
                "title": "直播间转化效率显著高于短视频，但曝光占比低",
                "segment": "投放场景",
                "severity": "低",
                "evidence": f"直播间 CVR {sc[1]['cvr']*100:.1f}% vs 短视频 {sc[0]['cvr']*100:.1f}%；"
                            f"曝光占比 {sc[1]['share']*100:.0f}% vs {sc[0]['share']*100:.0f}%",
                "recommendation": "逐步提升直播场景流量配比（生态博弈面板可看权衡）",
                "action": {"tab": "拍卖与博弈", "label": "看生态博弈", "prefill": {}},
            })

    # 5) ROI 预算再分配（广告主优化侧）
    m_roi, m_spend = [], []
    for mch in bundle.merchants:
        mm = np.array([a["id"] for a in bundle.ads
                       if a["merchant_id"] == mch["id"]])
        rows = np.isin(L["ad_id"], mm)
        sp = float(L["cost"][rows].sum())
        g = float(L["gmv"][rows].sum())
        m_roi.append(g / max(sp, 1e-9))
        m_spend.append(sp)
    m_roi, m_spend = np.array(m_roi), np.array(m_spend)
    low_mask = m_roi < np.median(m_roi)
    high_mask = m_roi >= np.quantile(m_roi, 0.75)
    moved = float(0.2 * m_spend[low_mask].sum())
    roi_low = float(np.average(m_roi[low_mask], weights=m_spend[low_mask] + 1e-9))
    roi_high = float(np.average(m_roi[high_mask], weights=m_spend[high_mask] + 1e-9))
    est_lift = moved * (roi_high * 0.85 - roi_low)   # 0.85 = 边际收益递减折扣
    moves = []
    for mch in bundle.merchants:
        i = mch["id"]
        if low_mask[i] and m_spend[i] > 0:
            moves.append({"merchant": mch["name"], "from_roi": round(float(m_roi[i]), 2),
                          "move_spend": round(float(m_spend[i] * 0.2), 2)})
    findings.append({
        "id": "bid_realloc",
        "kind": "bid_realloc",
        "title": "预算再分配：低 ROI 商家 → 头部 ROI 商家",
        "segment": "商家预算",
        "severity": "高",
        "evidence": f"低效商家 ROI {roi_low:.1f} vs 头部商家 ROI {roi_high:.1f}，"
                    f"可迁移预算 {moved:.1f} 元",
        "recommendation": f"迁移 20% 预算，预计 GMV 增量 +{est_lift:.1f}",
        "action": {"tab": "数据与洞察", "label": "看商家明细", "prefill": {}},
    })
    findings.sort(key=lambda f: 0 if f["severity"] == "高" else 1 if f["severity"] == "中" else 2)
    return {
        "findings": findings[:8],
        "reallocation": {"moves": moves, "total_moved": round(moved, 2),
                         "est_gmv_lift": round(float(est_lift), 2), "haircut": 0.85},
        "summary": f"发现 {len(findings)} 个业务机会：{len([f for f in findings if f['severity']=='高'])} 个高优",
    }
