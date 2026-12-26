#!/usr/bin/env python3
"""端到端冒烟测试（纯 stdlib urllib）：验证 Demo 的全部核心不变式。

用法：先启动服务（./start.sh），再执行
    python3 tests/smoke_test.py [BASE_URL]
默认 BASE_URL=http://127.0.0.1:8000
"""
import json
import math
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  — {detail}" if detail and not cond else ""))


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jget(path):
    code, raw = req("GET", path)
    assert code == 200, f"GET {path} -> {code}: {raw[:200]}"
    return json.loads(raw)


def jpost(path, body=None):
    code, raw = req("POST", path, body)
    if code != 200:
        return None, code, raw
    return json.loads(raw), code, raw


def wait_ready(timeout=90):
    for _ in range(timeout):
        s = jget("/api/status")
        if s.get("ready"):
            return s
        time.sleep(2)
    raise RuntimeError("服务未在限时内就绪")


def main():
    print("== 启动 ==")
    s = wait_ready()
    check("服务就绪", s["ready"], s.get("error"))
    check("全部构建步骤成功", all(x["status"] == "ok" for x in s["steps"]),
          str([(x["name"], x["status"]) for x in s["steps"] if x["status"] != "ok"]))
    check("构建耗时 3~60s", 3000 <= s["build_ms"] <= 60000, f"{s['build_ms']}ms")

    print("== 数据 ==")
    d = jget("/api/data/summary")
    check("用户 600 / 广告 240 / 曝光 6w", d["users"] == 600 and d["ads"] == 240
          and d["impressions"] == 60000, str(d))
    check("CTR 区间 [0.03,0.07]", 0.03 <= d["ctr"] <= 0.07, d["ctr"])
    check("CVR 区间 [0.10,0.30]", 0.10 <= d["cvr_given_click"] <= 0.30, d["cvr_given_click"])
    check("源域信号 1.5w", d["source_rows"] == 15000)
    _, raw = req("GET", "/api/images/ad-0.png")
    check("广告图 PNG 可解", raw[:8] == b"\x89PNG\r\n\x1a\n")

    print("== 精排 ==")
    m = jget("/api/model/metrics")
    check("MLP ≥ LR + 0.01", m["auc"] >= m["baselines"]["lr"]["auc"] + 0.01,
          f"{m['auc']} vs {m['baselines']['lr']['auc']}")
    check("LR AUC ≥ 0.68", m["baselines"]["lr"]["auc"] >= 0.68, m["baselines"]["lr"]["auc"])
    check("MLP AUC 区间 [0.72,0.90]", 0.72 <= m["auc"] <= 0.90, m["auc"])
    check("pCVR AUC ≥ 0.55", m["pcvr_auc"] >= 0.55, m["pcvr_auc"])
    check("损失曲线下降", m["loss_curve"][-1] < 0.85 * m["loss_curve"][0])
    gap = max(abs(c["pred"] - c["actual"]) for c in m["calibration"])
    check("校准最大偏差 < 0.03", gap < 0.03, gap)
    check("图嵌入消融增益 ≥ 0", m["ablation_graph"]["delta_auc"] > -0.001,
          m["ablation_graph"]["delta_auc"])

    print("== 信息流 + 在线学习闭环 ==")
    r, _, _ = jpost("/api/feed/request", {"user_id": 7, "hour": 20})
    check("返回 8 条", len(r["items"]) == 8, len(r["items"]))
    ranks = [it["rank"] for it in r["items"]]
    check("排名 1..8", ranks == list(range(1, 9)), ranks)
    ecpms = [it["ecpm"] for it in r["items"]]
    check("按 eCPM 降序", ecpms == sorted(ecpms, reverse=True), ecpms)
    a, b = m["calibration_params"]["ctr"]
    for it in r["items"]:
        e = it["bid"] * it["pctr"] * 1000
        check(f"ad{it['ad_id']} eCPM 公式", abs(it["ecpm"] - e) < 0.5, f"{it['ecpm']} vs {e}")
        zs = sum(g["contrib"] for g in it["explain"]["groups"])
        z = it["explain"]["logit"]
        check(f"ad{it['ad_id']} 归因恒等式", abs(zs - z) < 6e-5, f"{zs} vs {z}")
        p_cal = 1 / (1 + math.exp(-(a * z + b)))
        check(f"ad{it['ad_id']} 校准一致性", abs(it["pctr"] - p_cal) < 1e-4,
              f"{it['pctr']} vs {p_cal}")
    rid, ad = r["request_id"], r["items"][0]["ad_id"]
    v0 = jget("/api/model/metrics")["online"]["version"]
    fb, _, _ = jpost("/api/feed/feedback", {"request_id": rid, "ad_id": ad, "action": "click"})
    check("点击反馈成功", fb["state"] == "clicked", fb.get("detail"))
    b0 = next(x for x in fb["before"] if x["ad_id"] == ad)
    a0 = next(x for x in fb["after"] if x["ad_id"] == ad)
    check("点击广告 pCTR 上升", a0["pctr"] > b0["pctr"], f"{b0['pctr']} -> {a0['pctr']}")
    check("在线版本 +1", fb["online"]["version"] == v0 + 1,
          f"{fb['online']['version']} vs {v0 + 1}")
    _, code, _ = jpost("/api/feed/feedback", {"request_id": rid, "ad_id": ad, "action": "click"})
    check("重复点击 409", code == 409, code)
    fb2, _, _ = jpost("/api/feed/feedback", {"request_id": rid, "ad_id": ad, "action": "convert"})
    check("下单后状态 done", fb2["state"] == "done", fb2.get("detail"))
    _, code, _ = jpost("/api/feed/feedback", {"request_id": rid, "ad_id": ad, "action": "skip"})
    check("结束后反馈 409", code == 409, code)
    _, _, _ = jpost("/api/model/reset-online")
    m2 = jget("/api/model/metrics")
    check("在线参数重置", m2["online"]["n_feedback"] == 0)

    print("== 迁移学习 ==")
    t = jget("/api/transfer/results")
    check("源域 AUC ≥ 0.55", t["source"]["auc"] >= 0.55, t["source"]["auc"])
    check("5 档样本量", len(t["curve"]) == 5)
    c0 = t["curve"][0]
    c1 = t["curve"][-1]
    g0 = max(c0["frozen"]["mean"], c0["finetune"]["mean"]) - c0["scratch"]["mean"]
    g1 = max(c1["frozen"]["mean"], c1["finetune"]["mean"]) - c1["scratch"]["mean"]
    check("小样本迁移增益 > 0", g0 > 0.005, g0)
    check("大样本差距收窄", g1 < g0 or abs(g1 - g0) < 0.005, f"{g0} -> {g1}")

    print("== 图学习 ==")
    g = jget("/api/graph/overview")
    check("链接预测 AUC ≥ 0.60", g["stats"]["link_pred"]["auc"] >= 0.60,
          g["stats"]["link_pred"]["auc"])
    check("可视化节点 120", len(g["viz"]["nodes"]) == 120, len(g["viz"]["nodes"]))
    sim = jget("/api/graph/similar?type=user&id=7&k=5")
    check("相似用户检索 5 条", len(sim["similar"]) == 5 and len(sim["related"]) == 5)

    print("== RL 出价 ==")
    rl = jget("/api/rl/policy")
    check("Q 表 9×6", len(rl["q"]) == 9 and len(rl["q"][0]) == 6)
    check("门控通过：学习策略 ≥ 固定 1.0×", rl["passed_gate"],
          f"{rl['eval']['learned']['profit']} vs 1.0x")
    rl2, _, _ = jpost("/api/rl/train", {"episodes": 150})
    check("重训回合数生效", rl2["config"]["episodes"] == 150)

    print("== 博弈论 ==")
    gsp, _, _ = jpost("/api/games/gsp", {})
    check("纳什均衡验证通过", gsp["nash"]["verified"], str(gsp["nash"]["rounds"]))
    check("均衡迭代 < 100 轮", gsp["nash"]["rounds"] < 100)
    check("收益差距 < 15%", gsp["rev_gap_pct"] < 0.15, gsp["rev_gap_pct"])
    eco, _, _ = jpost("/api/games/ecosystem", {})
    o = eco["optima"]
    check("三方最优排序 f_myopic > f_social ≥ f_retention",
          o["f_myopic"] > o["f_social"] >= o["f_retention"], str(o))

    print("== LLM / Diffusion / 多模态 / 创意 ==")
    cp, _, _ = jpost("/api/llm/copy", {"category": 0, "n": 3, "seed": 1})
    check("生成 3 条文案（含中文）", len(cp["items"]) == 3
          and all(any("一" <= c <= "鿿" for c in it["text"]) for it in cp["items"]),
          [it["text"] for it in cp["items"]])
    check("文案打分有序", all(cp["items"][i]["score"] >= cp["items"][i + 1]["score"]
                              for i in range(2)))
    df1, _, _ = jpost("/api/diffusion/generate", {"category": 4, "n": 2, "seed": 77, "trace": True})
    check("扩散损失下降 ≥ 50%", df1["train"]["loss_end"] < 0.5 * df1["train"]["loss_start"],
          f"{df1['train']['loss_start']} -> {df1['train']['loss_end']}")
    check("去噪过程帧存在", len(df1["items"][0]["frames_urls"]) >= 4)
    _, raw1 = req("GET", df1["items"][0]["image_url"])
    check("生成图 PNG 可解", raw1[:8] == b"\x89PNG\r\n\x1a\n")
    df2, _, _ = jpost("/api/diffusion/generate", {"category": 4, "n": 1, "seed": 77})
    _, raw2 = req("GET", df2["items"][0]["image_url"])
    check("同 seed 生成图字节级一致", raw1 == raw2)
    mm = jget("/api/multimodal/results")
    rows = {r["model"]: r["auc"] for r in mm["rows"]}
    towers = max(rows["纯文本塔"], rows["纯图像塔"], rows["表格特征"])
    check("晚期融合 ≥ 各单塔", rows["晚期融合"] >= towers, f"{rows['晚期融合']} vs {towers}")
    check("早期拼接 ≥ 表格特征", rows["早期拼接"] >= rows["表格特征"])
    cb, _, _ = jpost("/api/creative/generate", {"user_id": 7, "category": 0})
    check("6 个创意组合", len(cb["combos"]) == 6, len(cb["combos"]))
    check("组合 pCTR 无饱和", all(0 < c["pctr"] < 0.99 for c in cb["combos"]),
          [c["pctr"] for c in cb["combos"]])
    check("最优组合 = 最高 pCTR", cb["best"]["pctr"] == max(c["pctr"] for c in cb["combos"]))

    print("== 数据分析 ==")
    ov = jget("/api/analytics/overview")
    check("全景指标自洽", ov["kpis"]["impressions"] == 60000
          and abs(ov["kpis"]["ctr"] * 60000 - ov["kpis"]["clicks"]) < 5
          and ov["kpis"]["cvr"] * ov["kpis"]["clicks"] - ov["kpis"]["conversions"] < 5)
    op = jget("/api/analytics/opportunities")
    kinds = [f["kind"] for f in op["findings"]]
    check("机会 ≥ 3 条", len(op["findings"]) >= 3, kinds)
    check("含 low_ctr_high_bid 与 bid_realloc",
          "low_ctr_high_bid" in kinds and "bid_realloc" in kinds, kinds)

    print("== 重训与可复现 ==")
    before = jget("/api/data/summary")
    _, code, _ = jpost("/api/admin/retrain", {"seed": before["seed"]})
    check("重训受理", code == 200, code)
    _, code2, _ = jpost("/api/admin/retrain", {})
    check("重训期间重复提交 409", code2 == 409, code2)
    s2 = wait_ready(90)
    check("重训后版本 +1", s2["bundle_version"] == s["bundle_version"] + 1)
    after = jget("/api/data/summary")
    check("同 seed 数据可复现（dataset_sha 一致）", after["dataset_sha"] == before["dataset_sha"],
          f"{after['dataset_sha']} vs {before['dataset_sha']}")

    print()
    print(f"通过 {len(PASS)} / {len(PASS) + len(FAIL)}")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print("  ✗ " + f)
        sys.exit(1)
    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
