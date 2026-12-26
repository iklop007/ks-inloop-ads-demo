"""开发期核心链路测试：数据生成 → 特征 → 图 → 精排（不含 FastAPI）。"""
import sys
import time

sys.path.insert(0, ".")

import numpy as np

from app import config as C
from app.data import generator
from app.ml import features as F, graph as G, metrics as M, ranker as R


class Bundle:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def main():
    t0 = time.perf_counter()
    seed = 42
    data = generator.generate(seed)
    b = Bundle(seed=seed, users=data["users"], ads=data["ads"], merchants=data["merchants"],
               taxonomy=data["taxonomy"], train_logs=data["train_logs"], test_logs=data["test_logs"],
               source_rows=data["source_rows"], contents=data["contents"],
               ad_images=data["ad_images"], ad_latents=data["ad_latents"],
               dataset_sha=data["dataset_sha"])
    b.feats = F.build(b)
    print(f"[data+feats] {time.perf_counter()-t0:.2f}s  sha={data['dataset_sha']}")

    # 数据分布
    tl, te = data["train_logs"], data["test_logs"]
    ctr = tl["click"].mean()
    cvr = tl["convert"][tl["click"] == 1].mean()
    src = data["source_rows"]["label"].mean()
    print(f"[data] ctr={ctr:.4f} cvr_given_click={cvr:.4f} src_engage={src:.4f}")
    assert 0.03 <= ctr <= 0.07, f"CTR 超出目标区间: {ctr}"
    assert 0.10 <= cvr <= 0.30, f"CVR 超出目标区间: {cvr}"

    # PNG 可解码
    import zlib as z
    png_bytes = data["ad_images"][0]
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "PNG magic 错误"
    assert b"IHDR" in png_bytes[:40] and b"IDAT" in png_bytes[:60], "PNG chunk 错误"

    # 图
    g = G.train(b, np.random.default_rng(seed))
    b.graph_user_emb, b.graph_ad_emb = g["user_emb"], g["ad_emb"]
    print(f"[graph] link_auc={g['stats']['link_pred']['auc']} "
          f"loss {g['stats']['loss_curve'][0]:.4f}->{g['stats']['loss_curve'][-1]:.4f} "
          f"{time.perf_counter()-t0:.2f}s")

    # 精排
    rk = R.train(b, np.random.default_rng(seed + 1))
    print(f"[ranker] mlp_auc={rk['auc']} lr_auc={rk['baselines']['lr']['auc']} "
          f"prior={rk['baselines']['prior']['auc']} pcvr_auc={rk['pcvr_auc']} "
          f"params={rk['params']} time={rk['time_ms']}ms")
    print(f"[ranker] loss {rk['loss_curve'][0]:.4f}->{rk['loss_curve'][-1]:.4f}")
    print(f"[ranker] importance_groups: {[(r['key'], round(r['drop'],4)) for r in rk['importance_groups']]}")
    print(f"[ranker] graph ablation delta_auc={rk['ablation_graph']['delta_auc']}")

    # 校验不变式
    assert rk["auc"] >= rk["baselines"]["lr"]["auc"] + 0.01, "MLP 应显著优于 LR"
    assert rk["baselines"]["lr"]["auc"] >= 0.68, "LR 基线 AUC 过低"
    assert 0.72 <= rk["auc"] <= 0.90, f"MLP AUC 区间异常: {rk['auc']}"
    assert rk["pcvr_auc"] >= 0.55, f"pCVR AUC 过低: {rk['pcvr_auc']}"
    assert rk["loss_curve"][-1] < 0.85 * rk["loss_curve"][0], "损失未明显下降"
    cal = rk["calibration"]
    gap = max(abs(c["pred"] - c["actual"]) for c in cal)
    assert gap < 0.02, f"校准偏差过大: {gap}"
    assert rk["ablation_graph"]["delta_auc"] > -0.001, "图特征置换重要性不应为负"

    # 归因恒等式：Σ contrib == 原始 logit（无偏置 ReLU 网络的欧拉恒等式）
    esmm = rk["model"]
    x = F.log_matrix(b, {"user_id": np.array([7, 8]), "ad_id": np.array([10, 20]),
                         "hour": np.array([19.0, 10.0])})
    (pc, pv), (z1, z2, zc, zv) = esmm.forward(x, cache=True)
    contrib = esmm.explain(x)
    err = abs(contrib.sum(axis=1) - zc[:, 0])
    print(f"[explain] logit={zc[:,0].round(5)} contrib_sum_err={err.max():.2e}")
    assert err.max() < 1e-6, "归因恒等式不成立"

    print(f"\nALL CORE CHECKS PASSED  ({time.perf_counter()-t0:.2f}s)")


if __name__ == "__main__":
    main()
