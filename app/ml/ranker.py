"""精排模型：ESMM（Entire Space Multi-task Model，阿里 SIGIR'18）。

- 结构：85 维特征（含常数）→ 共享底层 32 → 16 → pCTR 塔 + pCVR 塔
- 无偏置 + ReLU → 网络对输入正齐次，由欧拉定理 f(x) = Σ∂f/∂xᵢ·xᵢ 严格成立，
  支撑信息流的"逐特征精确归因"（gradient×input 精确分解 logit）
- 损失：L = BCE(pCTR, click) + w·BCE(pCVR, click·convert)（全曝光空间训练 CVR）
- 基线：先验 CTR / 逻辑回归；评估：AUC、LogLoss、校准、组置换重要性
- 在线学习：用户反馈 → 单步 SGD 更新权重（返回更新前后预测）
"""
import time

import numpy as np

from app import config as C
from app.data import taxonomy
from app.ml import features as F
from app.ml import metrics as M
from app.ml import nn

FEATURE_NAMES = (["年龄桶·" + a for a in taxonomy.AGE_BUCKETS]
                 + ["性别"] + ["城市·" + c for c in taxonomy.CITY_TIERS]
                 + ["设备", "活跃度", "价格敏感"]
                 + ["兴趣·" + g["name"] for g in taxonomy.INTEREST_GROUPS]
                 + ["价格", "折扣", "质量", "出价", "场景"]
                 + ["品类·" + c["name"] for c in taxonomy.CATEGORIES]
                 + ["时段"] + [f"文本桶#{i}" for i in range(C.TEXT_DIM)]
                 + [f"图像桶#{i}" for i in range(8)] + [f"图像统计#{i}" for i in range(8)]
                 + [f"用户图嵌入#{i}" for i in range(C.GRAPH_DIM // 2)]
                 + [f"广告图嵌入#{i}" for i in range(C.GRAPH_DIM // 2)]
                 + ["兴趣×品类亲和", "价格匹配", "活跃×场景", "时段×场景",
                    "价格敏感×折扣", "设备×质量", "活跃×价格敏感"] + ["常数"])


class ESMM:
    def __init__(self, rng: np.random.Generator):
        self.W1 = nn.Linear(C.X_DIM, C.RANKER_SHARED, rng, bias=False)
        self.W2 = nn.Linear(C.RANKER_SHARED, C.RANKER_HEAD, rng, bias=False)
        self.Wc = nn.Linear(C.RANKER_HEAD, 1, rng, bias=False)
        self.Wv = nn.Linear(C.RANKER_HEAD, 1, rng, bias=False)
        self.all = [self.W1, self.W2, self.Wc, self.Wv]

    # ---------- 前向（cache 返回各层"激活前"值与原始 logits）----------
    def forward(self, x: np.ndarray, cache: bool = False):
        z1 = self.W1.forward(x)
        h1 = nn.relu(z1)
        z2 = self.W2.forward(h1)
        h2 = nn.relu(z2)
        zc = self.Wc.forward(h2)
        zv = self.Wv.forward(h2)
        out = (nn.sigmoid(zc), nn.sigmoid(zv))
        if cache:
            return out, (z1, z2, zc, zv)
        return out

    def predict(self, x: np.ndarray):
        with np.errstate(over="ignore"):
            return self.forward(x)

    def logits(self, x: np.ndarray):
        """原始 logits（未过 sigmoid）。"""
        z1 = self.W1.forward(x)
        h1 = nn.relu(z1)
        z2 = self.W2.forward(h1)
        h2 = nn.relu(z2)
        return self.Wc.forward(h2), self.Wv.forward(h2)

    # ---------- 训练 ----------
    def train_batch(self, x: np.ndarray, y: np.ndarray, yv: np.ndarray,
                    lr: float, w_cvr: float, t: int) -> float:
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        yv = np.asarray(yv, dtype=np.float64).reshape(-1, 1)
        (pc, pv), (z1, z2, zc, zv) = self.forward(x, cache=True)
        b = x.shape[0]
        dzc = (pc - y) / b
        dzv = w_cvr * (pv - yv) / b
        dh2 = dzc @ self.Wc.W.T + dzv @ self.Wv.W.T
        dh1 = (dh2 * (z2 > 0)) @ self.W2.W.T
        dh0 = (dh1 * (z1 > 0)) @ self.W1.W.T
        self.Wc.backward(dzc)
        self.Wv.backward(dzv)
        self.W2.backward(dh2)
        self.W1.backward(dh1)
        for layer in self.all:
            layer.adam_step(lr, t)
        return float(M.logloss(y, pc))

    # ---------- 归因（精确：gradient×input + 常数项）----------
    def explain(self, x: np.ndarray) -> np.ndarray:
        """返回 X_DIM 维逐特征贡献（贡献和 == logit，严格成立）。"""
        (pc, pv), (z1, z2, zc, zv) = self.forward(x, cache=True)
        grad = np.ones_like(pc)
        dh2 = grad @ self.Wc.W.T
        dh1 = (dh2 * (z2 > 0)) @ self.W2.W.T
        dh0 = (dh1 * (z1 > 0)) @ self.W1.W.T
        return dh0 * x

    # ---------- 在线学习（单步加权 SGD）----------
    def online_step(self, x: np.ndarray, y: np.ndarray, yv: np.ndarray, lr: float,
                    weights: np.ndarray | None = None) -> float:
        """一次在线 SGD 更新。weights 支持样本重要性加权（正样本稀少、
        价值高，通常给予更高权重——CTR 在线学习常见做法）。"""
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        yv = np.asarray(yv, dtype=np.float64).reshape(-1, 1)
        if weights is None:
            weights = np.ones(len(y))
        weights = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
        wsum = max(weights.sum(), 1e-9)
        (pc, pv), (z1, z2, zc, zv) = self.forward(x, cache=True)
        dzc = weights * (pc - y) / wsum
        dzv = C.RANKER_CVR_WEIGHT * weights * (pv - yv) / wsum
        dh2 = dzc @ self.Wc.W.T + dzv @ self.Wv.W.T
        dh1 = (dh2 * (z2 > 0)) @ self.W2.W.T
        self.Wc.gW = self.Wc.x.T @ dzc
        self.Wv.gW = self.Wv.x.T @ dzv
        self.W2.gW = self.W2.x.T @ dh2
        self.W1.gW = self.W1.x.T @ dh1
        w0 = sum(float(np.linalg.norm(l.W)) for l in self.all)
        # 只更新塔头（Wc/Wv）：在线反馈批量极小，冻结共享层避免表征漂移，
        # 这是工业在线学习的安全设计（head-only fine-tuning）
        for layer in (self.Wc, self.Wv):
            layer.W -= lr * layer.gW
        w1 = sum(float(np.linalg.norm(l.W)) for l in self.all)
        return abs(w1 - w0) / max(w0, 1e-9)

    def n_params(self) -> int:
        return sum(l.n_params() for l in self.all)

    def snapshot(self) -> list[np.ndarray]:
        return [l.W.copy() for l in self.all]

    def restore(self, snap: list[np.ndarray]) -> None:
        for l, w in zip(self.all, snap):
            l.W = w.copy()


class LogisticRegression:
    def __init__(self, dim: int, rng: np.random.Generator):
        self.w = rng.normal(0, 0.02, size=(dim, 1))
        self.rng = rng

    def train(self, x: np.ndarray, y: np.ndarray, epochs: int = 15, lr: float = 0.05,
              batch: int = 256):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n = len(y)
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                p = nn.sigmoid(x[idx] @ self.w)
                self.w -= lr * (x[idx].T @ (p - y[idx]) / len(idx) + 1e-4 * self.w)
        return self

    def predict(self, x: np.ndarray):
        return nn.sigmoid(x @ self.w)


def group_permutation_importance(esmm: ESMM, x: np.ndarray, y: np.ndarray,
                                 repeats: int = 3, seed: int = 0) -> dict:
    """组置换重要性：打乱该组特征列后 AUC 的下降量（图嵌入组即消融实验）。"""
    rng = np.random.default_rng(seed)
    base_auc = M.auc(y, esmm.predict(x)[0][:, 0])
    result = []
    for name, sl in F.GROUP_SLICES.items():
        if name == "常数(bias)":
            continue
        drops = []
        for _ in range(repeats):
            xs = x.copy()
            cols = np.arange(sl.start, sl.stop)
            perm = rng.permutation(len(xs))
            xs[:, cols] = xs[perm][:, cols]
            drops.append(base_auc - M.auc(y, esmm.predict(xs)[0][:, 0]))
        result.append({"key": name, "drop": float(np.mean(drops)),
                       "std": float(np.std(drops))})
    total = sum(max(r["drop"], 0) for r in result)
    for r in result:
        r["share"] = r["drop"] / total if total > 0 else 0.0
    return result


def feature_importance(esmm: ESMM, x: np.ndarray, y: np.ndarray, top: int = 12) -> list[dict]:
    """基于梯度×输入的逐特征重要性（测试集均值）。"""
    g = np.zeros(C.X_DIM)
    for start in range(0, len(x), 2048):
        batch = x[start:start + 2048]
        (pc, _), (z1, z2, zc, zv) = esmm.forward(batch, cache=True)
        grad = np.ones_like(pc)
        dh2 = grad @ esmm.Wc.W.T
        dh1 = (dh2 * (z2 > 0)) @ esmm.W2.W.T
        dh0 = (dh1 * (z1 > 0)) @ esmm.W1.W.T
        g += np.abs(dh0 * batch).sum(axis=0)
    order = np.argsort(g[:-1])[::-1][:top]
    return [{"name": FEATURE_NAMES[i], "score": float(g[i])} for i in order]


def train(bundle, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    x_tr = F.log_matrix(bundle, bundle.train_logs)
    x_te = F.log_matrix(bundle, bundle.test_logs)
    y_tr = bundle.train_logs["click"]
    y_te = bundle.test_logs["click"]
    yv_tr = bundle.train_logs["click"] * bundle.train_logs["convert"]
    yv_te = bundle.test_logs["click"] * bundle.test_logs["convert"]

    # ---------- 基线 ----------
    prior = float(y_tr.mean())
    lr_model = LogisticRegression(C.X_DIM, rng).train(x_tr, y_tr)
    baselines = {
        "prior": {"auc": round(M.auc(y_te, np.full_like(y_te, prior)), 4),
                  "logloss": round(M.logloss(y_te, np.full_like(y_te, prior)), 4)},
        "lr": {"auc": round(M.auc(y_te, lr_model.predict(x_te)[:, 0]), 4),
               "logloss": round(M.logloss(y_te, lr_model.predict(x_te)[:, 0]), 4)},
    }

    # ---------- ESMM ----------
    esmm = ESMM(rng)
    n = len(x_tr)
    steps_per_epoch = max(1, n // C.RANKER_BATCH)
    loss_curve = []
    for epoch in range(C.RANKER_EPOCHS):
        perm = rng.permutation(n)
        ep_loss = 0.0
        for st in range(steps_per_epoch):
            idx = perm[st * C.RANKER_BATCH:(st + 1) * C.RANKER_BATCH]
            ep_loss += esmm.train_batch(x_tr[idx], y_tr[idx], yv_tr[idx],
                                        C.RANKER_LR, C.RANKER_CVR_WEIGHT,
                                        epoch * steps_per_epoch + st + 1)
        loss_curve.append(round(ep_loss / steps_per_epoch, 6))

    # ---------- Platt 校准（在训练集 logit 上拟合 a·z+b，标准精排校准手段）----------
    zc_tr, zv_tr = esmm.logits(x_tr)
    cal_ctr = _fit_platt(zc_tr[:, 0], y_tr)
    cal_cvr = _fit_platt(zv_tr[:, 0], yv_tr)

    def _cal_p(z, params):
        return nn.sigmoid(params[0] * z + params[1])

    zc_te, zv_te = esmm.logits(x_te)
    pctr_te = _cal_p(zc_te[:, 0], cal_ctr)
    pcvr_te = _cal_p(zv_te[:, 0], cal_cvr)
    click_mask = y_te == 1
    auc_ctr = M.auc(y_te, pctr_te)
    auc_cvr = M.auc(yv_te[click_mask], pcvr_te[click_mask]) if click_mask.any() else 0.5
    imp_groups = group_permutation_importance(esmm, x_te, y_te)
    cal = M.calibration(y_te, pctr_te)
    feats_imp = feature_importance(esmm, x_te, y_te)
    graph_imp = next((r for r in imp_groups if r["key"] == "图嵌入"), {"drop": 0.0})

    result = {
        "model": esmm,
        "snapshot": esmm.snapshot(),
        "params": esmm.n_params(),
        "samples": int(n),
        "epochs": C.RANKER_EPOCHS,
        "time_ms": int((time.perf_counter() - t0) * 1000),
        "auc": round(auc_ctr, 4),
        "logloss": round(M.logloss(y_te, pctr_te), 4),
        "pcvr_auc": round(auc_cvr, 4),
        "baselines": baselines,
        "calibration": cal,
        "calibration_params": {"ctr": [round(float(cal_ctr[0]), 5), round(float(cal_ctr[1]), 5)],
                               "cvr": [round(float(cal_cvr[0]), 5), round(float(cal_cvr[1]), 5)]},
        "importance_groups": [{"key": r["key"], "name": r["key"], "drop": round(r["drop"], 5),
                               "std": round(r["std"], 5), "share": round(r["share"], 4)}
                              for r in imp_groups],
        "importance_features": feats_imp,
        "loss_curve": loss_curve,
        "ablation_graph": {"key": "图嵌入", "delta_auc": round(graph_imp["drop"], 5)},
        "feature_names": FEATURE_NAMES,
    }
    return result


def _fit_platt(z: np.ndarray, y: np.ndarray, steps: int = 800, lr: float = 0.05) -> tuple:
    """在 logit 上拟合校准参数 (a, b)：p = σ(a·z + b)。"""
    z = np.asarray(z, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    a, b = 1.0, 0.0
    for _ in range(steps):
        p = nn.sigmoid(a * z + b).ravel()
        err = p - y
        da = float((err * z).mean())
        db = float(err.mean())
        a -= lr * da
        b -= lr * db
    return a, b


def calibrated_pctr(ranker: dict, z: np.ndarray) -> np.ndarray:
    """原始 logit → 校准后 pCTR。"""
    a, b = ranker["calibration_params"]["ctr"]
    return nn.sigmoid(a * z + b)


def calibrated_pcvr(ranker: dict, z: np.ndarray) -> np.ndarray:
    a, b = ranker["calibration_params"]["cvr"]
    return nn.sigmoid(a * z + b)
