"""迁移学习：内容域(源) → 广告域(目标) 的小样本 CTR 学习曲线。

业务含义（内循环广告冷启动）：新广告主/新品类样本稀少时，直接训练
效果差；利用平台海量"内容互动"数据预训练共享表征，再迁移到广告
CTR 任务，小样本下显著提效。

实验设计（同构特征空间，与精排 ESMM 相同的无偏置 ReLU 结构）：
- 源任务：内容互动率预测（1.5w 样本，同 86 维特征空间）
- 目标任务：广告 CTR（n = 500/1000/2000/4000/8000）
- 三种策略 × 多 seed：
    scratch   — 目标域从零训练
    frozen    — 冻结源域预训练共享层，只训练输出头
    finetune  — 源域预训练权重初始化，全量微调
输出学习曲线（均值 ± 区间），证明小样本下迁移学习增益。
"""
import time

import numpy as np

from app import config as C
from app.data import palette
from app.ml import features as F
from app.ml import metrics as M
from app.ml import nn


class CTRNet:
    """与精排 ESMM 的 CTR 部分同构：无偏置 ReLU，可迁移共享层。"""

    def __init__(self, rng: np.random.Generator):
        self.W1 = nn.Linear(C.X_DIM, C.RANKER_SHARED, rng, bias=False)
        self.W2 = nn.Linear(C.RANKER_SHARED, C.RANKER_HEAD, rng, bias=False)
        self.Wc = nn.Linear(C.RANKER_HEAD, 1, rng, bias=False)
        self.all = [self.W1, self.W2, self.Wc]

    def forward(self, x, cache=False):
        z1 = self.W1.forward(x)
        h1 = nn.relu(z1)
        z2 = self.W2.forward(h1)
        h2 = nn.relu(z2)
        zc = self.Wc.forward(h2)
        if cache:
            return nn.sigmoid(zc), (z1, z2)
        return nn.sigmoid(zc)

    def train_batch(self, x, y, lr, t):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        pc, (z1, z2) = self.forward(x, cache=True)
        b = x.shape[0]
        dzc = (pc - y) / b
        dh2 = dzc @ self.Wc.W.T
        dh1 = (dh2 * (z2 > 0)) @ self.W2.W.T
        self.Wc.backward(dzc)
        self.W2.backward(dh2)
        self.W1.backward(dh1)
        for layer in self.all:
            layer.adam_step(lr, t)

    def load_shared(self, other: "CTRNet") -> None:
        self.W1.W = other.W1.W.copy()
        self.W2.W = other.W2.W.copy()

    def freeze_shared(self, frozen: bool) -> None:
        self.shared_frozen = frozen


def _source_features(bundle) -> tuple[np.ndarray, np.ndarray]:
    """源域（种草互动）特征矩阵：与广告域完全同构的 86 维空间。"""
    sr = bundle.source_rows
    return (F.rows(bundle, sr["user_id"], sr["ad_id"], sr["hour"]),
            sr["label"])


def _train_model(model: CTRNet, x: np.ndarray, y: np.ndarray, rng, epochs: int,
                 lr: float, batch: int, frozen: bool = False, t0: int = 0) -> None:
    n = len(x)
    steps_per_epoch = max(1, n // batch)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for st in range(steps_per_epoch):
            idx = perm[st * batch:(st + 1) * batch]
            model.train_batch(x[idx], y[idx], lr, t0 + ep * steps_per_epoch + st + 1)
            if frozen:  # 冻结共享层：训练后恢复
                model.W1.W = model._frozen_W1
                model.W2.W = model._frozen_W2


def run(bundle, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    x_src, y_src = _source_features(bundle)
    n_src = len(x_src)
    perm = rng.permutation(n_src)
    n_tr = int(n_src * 0.8)
    src_tr_x, src_tr_y = x_src[perm[:n_tr]], y_src[perm[:n_tr]]
    src_te_x, src_te_y = x_src[perm[n_tr:]], y_src[perm[n_tr:]]

    # ---- 源任务预训练 ----
    src_model = CTRNet(rng)
    src_rng = np.random.default_rng(bundle.seed)
    _train_model(src_model, src_tr_x, src_tr_y, src_rng,
                 C.TRANSFER_SOURCE_EPOCHS, 1e-3, 256)
    src_auc = M.auc(src_te_y, src_model.forward(src_te_x)[:, 0])

    # ---- 目标域学习曲线 ----
    tl = bundle.train_logs
    x_t = F.log_matrix(bundle, tl)
    y_t = tl["click"]
    x_test = F.log_matrix(bundle, bundle.test_logs)
    y_test = bundle.test_logs["click"]

    curve = []
    for n in C.TRANSFER_SIZES:
        entry = {"n": n, "scratch": [], "frozen": [], "finetune": []}
        reps = 4 if n <= 2000 else C.TRANSFER_SEEDS   # 小样本方差大，多做重复实验
        for rep in range(reps):
            rng_t = np.random.default_rng(bundle.seed * 31 + n * 7 + rep)
            pick = rng_t.permutation(len(x_t))[:n]
            xn, yn = x_t[pick], y_t[pick]
            steps_per_epoch = max(1, n // 512)
            epochs = max(4, min(25, 300 // steps_per_epoch))
            # scratch
            m = CTRNet(rng_t)
            _train_model(m, xn, yn, rng_t, epochs, 1e-3, 512)
            entry["scratch"].append(M.auc(y_test, m.forward(x_test)[:, 0]))
            # frozen
            m = CTRNet(rng_t)
            m.load_shared(src_model)
            m._frozen_W1 = m.W1.W.copy()
            m._frozen_W2 = m.W2.W.copy()
            _train_model(m, xn, yn, rng_t, epochs, 1e-3, 512, frozen=True)
            entry["frozen"].append(M.auc(y_test, m.forward(x_test)[:, 0]))
            # finetune（预训练初始化 + 同学习率微调）
            m = CTRNet(rng_t)
            m.load_shared(src_model)
            _train_model(m, xn, yn, rng_t, epochs, 1e-3, 512)
            entry["finetune"].append(M.auc(y_test, m.forward(x_test)[:, 0]))
        for k in ("scratch", "frozen", "finetune"):
            vals = entry[k]
            entry[k] = {"mean": round(float(np.mean(vals)), 4),
                        "lo": round(float(np.min(vals)), 4),
                        "hi": round(float(np.max(vals)), 4)}
        curve.append(entry)

    return {
        "source": {"name": "内容互动(源域)", "rows": int(n_src),
                   "auc": round(src_auc, 4)},
        "target": {"name": "广告CTR(目标域)", "rows": int(len(x_t))},
        "sizes": C.TRANSFER_SIZES,
        "curve": curve,
        "test_rows": int(len(y_test)),
        "time_ms": int((time.perf_counter() - t0) * 1000),
    }
