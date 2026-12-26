"""多模态对照实验：量化文本/图像/表格特征各自与联合的 CTR 预测能力。

业务含义：广告创意由"文案 + 图片 + 结构化信息"构成，哪部分信号强？
单塔各自能学到什么？融合是否带来增益？—— 5 组受控对照回答这些问题。

模型（同一训练/测试集，15 epochs，Adam）：
  纯文本塔   16 → 32 → 8 → 1
  纯图像塔   16 → 24 → 8 → 1
  表格特征   37 → 48 → 16 → 1   （用户16 + 广告上下文14 + 交叉7）
  早期拼接   69 → 64 → 1        （表格 + 文本 + 图像直接拼接）
  晚期融合   各塔编码后拼接 32 → 32 → 1
"""
import time

import numpy as np

from app import config as C
from app.ml import features as F
from app.ml import metrics as M
from app.ml import nn


def _train_mlp(mlp: nn.MLP, x: np.ndarray, y: np.ndarray, rng, epochs: int,
               lr: float = 2e-3, batch: int = None) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    batch = batch or C.MM_BATCH
    n = len(x)
    steps = max(1, n // batch)
    t = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        for st in range(steps):
            idx = perm[st * batch:(st + 1) * batch]
            t += 1
            z = mlp.forward(x[idx], cache=True)
            p = nn.sigmoid(z)
            dz = (p - y[idx]) / len(idx)
            mlp.backward(dz)
            mlp.adam_step(lr)
    return float(M.logloss(y, nn.sigmoid(mlp.forward(x))))


def run(bundle, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    x_tr = F.log_matrix(bundle, bundle.train_logs)
    x_te = F.log_matrix(bundle, bundle.test_logs)
    y_tr = bundle.train_logs["click"]
    y_te = bundle.test_logs["click"]

    # 特征组切片
    sl_user = F.GROUP_SLICES["用户特征"]
    sl_adtxt = F.GROUP_SLICES["广告与上下文"]
    sl_text = F.GROUP_SLICES["文本嵌入"]
    sl_img = F.GROUP_SLICES["图像特征"]
    sl_cross = F.GROUP_SLICES["交叉特征"]
    tab_cols = np.r_[np.arange(sl_user.start, sl_user.stop),
                     np.arange(sl_adtxt.start, sl_adtxt.stop),
                     np.arange(sl_cross.start, sl_cross.stop)]

    x_tab = np.concatenate([x_tr[:, tab_cols], x_te[:, tab_cols]])
    x_text = np.concatenate([x_tr[:, sl_text], x_te[:, sl_text]])
    x_img = np.concatenate([x_tr[:, sl_img], x_te[:, sl_img]])
    x_early = np.concatenate([x_tr[:, np.r_[tab_cols, sl_text, sl_img]],
                              x_te[:, np.r_[tab_cols, sl_text, sl_img]]])
    n_tr = len(x_tr)

    results = []
    # 1) 纯文本塔
    m = nn.MLP([C.TEXT_DIM, 32, 8, 1], rng, act="relu")
    _train_mlp(m, x_text[:n_tr], y_tr, np.random.default_rng(1), C.MM_EPOCHS)
    results.append(_eval("纯文本塔", m, x_text[n_tr:], y_te))

    # 2) 纯图像塔
    m = nn.MLP([C.IMG_DIM, 24, 8, 1], rng, act="relu")
    _train_mlp(m, x_img[:n_tr], y_tr, np.random.default_rng(2), C.MM_EPOCHS)
    results.append(_eval("纯图像塔", m, x_img[n_tr:], y_te))

    # 3) 表格特征
    m = nn.MLP([len(tab_cols), 48, 16, 1], rng, act="relu")
    _train_mlp(m, x_tab[:n_tr], y_tr, np.random.default_rng(3), C.MM_EPOCHS)
    results.append(_eval("表格特征", m, x_tab[n_tr:], y_te))

    # 4) 早期拼接
    m = nn.MLP([x_early.shape[1], 64, 1], rng, act="relu")
    _train_mlp(m, x_early[:n_tr], y_tr, np.random.default_rng(4), C.MM_EPOCHS)
    results.append(_eval("早期拼接", m, x_early[n_tr:], y_te))

    # 5) 晚期融合（各塔 + 融合层，联合训练）
    rng5 = np.random.default_rng(5)
    late = _LateFusion(rng5)
    _train_late(late, x_tab[:n_tr], x_text[:n_tr], x_img[:n_tr], y_tr,
                np.random.default_rng(6), C.MM_EPOCHS)
    results.append(_eval_late("晚期融合", late, x_tab[n_tr:], x_text[n_tr:], x_img[n_tr:], y_te))

    results.sort(key=lambda r: -r["auc"])
    return {
        "rows": results,
        "dims": {"text": C.TEXT_DIM, "image": C.IMG_DIM, "tabular": len(tab_cols),
                 "early": x_early.shape[1]},
        "config": {"epochs": C.MM_EPOCHS, "batch": C.MM_BATCH},
        "time_ms": int((time.perf_counter() - t0) * 1000),
    }


class _LateFusion:
    def __init__(self, rng):
        self.tab = nn.MLP([37, 48, 16], rng, act="relu")
        self.txt = nn.MLP([C.TEXT_DIM, 32, 8], rng, act="relu")
        self.img = nn.MLP([C.IMG_DIM, 24, 8], rng, act="relu")
        self.fuse = nn.MLP([32, 32, 1], rng, act="relu")

    def forward(self, xt, xx, xi, cache=False):
        h = np.concatenate([self.tab.forward(xt, cache), self.txt.forward(xx, cache),
                            self.img.forward(xi, cache)], axis=1)
        return self.fuse.forward(h, cache)

    def backward(self, dout):
        # 融合层反向
        dh = self.fuse.backward(dout)
        # 塔内反向：分别取对应段
        self.tab.backward(dh[:, :16])
        self.txt.backward(dh[:, 16:24])
        self.img.backward(dh[:, 24:32])
        return dh


def _train_late(late: _LateFusion, xt, xx, xi, y, rng, epochs):
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n = len(y)
    batch = C.MM_BATCH
    steps = max(1, n // batch)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for st in range(steps):
            idx = perm[st * batch:(st + 1) * batch]
            z = late.forward(xt[idx], xx[idx], xi[idx], cache=True)
            p = nn.sigmoid(z)
            late.backward((p - y[idx]) / len(idx))
            for net in (late.tab, late.txt, late.img, late.fuse):
                net.adam_step(1e-3)


def _eval(name, m: nn.MLP, x, y):
    p = nn.sigmoid(m.forward(x))
    return {"model": name, "key": name, "auc": round(M.auc(y, p), 4),
            "logloss": round(M.logloss(y, p), 4), "params": m.n_params()}


def _eval_late(name, late: _LateFusion, xt, xx, xi, y):
    p = nn.sigmoid(late.forward(xt, xx, xi))
    params = late.tab.n_params() + late.txt.n_params() + late.img.n_params() + late.fuse.n_params()
    return {"model": name, "key": name, "auc": round(M.auc(y, p), 4),
            "logloss": round(M.logloss(y, p), 4), "params": params}
