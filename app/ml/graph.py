"""图学习：LightGCN（SIGIR'20）在用户-广告二部图上的嵌入学习。

- 二部图：曝光/点击日志构建，边权 = 1 + 3×点击（点击是更强的正反馈）
- 传播：E^{k+1} = Ã E^k（对称归一化邻接矩阵），最终嵌入 = (E0+E1+E2)/3
- 训练：BPR 损失（用户→点击广告 优于 未点击广告）+ L2 正则
- 产出：16 维图嵌入（用户 8 + 广告 8）接入精排；链接预测 AUC；
  消融实验（在 ranker.py 中对比有无图特征）量化图学习的业务增益。
"""
import numpy as np

from app import config as C
from app.ml import metrics as M


def build_adjacency(train_logs: dict) -> np.ndarray:
    """构建 (N_USERS, N_ADS) 对称归一化加权邻接矩阵。"""
    A = np.zeros((C.N_USERS, C.N_ADS))
    w = 1.0 + 3.0 * train_logs["click"]
    np.add.at(A, (train_logs["user_id"], train_logs["ad_id"]), w)
    deg_u = A.sum(axis=1)
    deg_a = A.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        A = A / np.sqrt(np.maximum(deg_u[:, None], 1e-12)) / np.sqrt(np.maximum(deg_a[None, :], 1e-12))
    return np.nan_to_num(A)


def propagate(A: np.ndarray, E_u: np.ndarray, E_a: np.ndarray, layers: int):
    """返回每层嵌入列表 [E0, E1, ...]（用户/广告各自）。"""
    u_layers, a_layers = [E_u], [E_a]
    for _ in range(layers):
        u_layers.append(A @ a_layers[-1])
        a_layers.append(A.T @ u_layers[-2])
    return u_layers, a_layers


def final_embeddings(u_layers, a_layers):
    F_u = sum(u_layers) / len(u_layers)
    F_a = sum(a_layers) / len(a_layers)
    return F_u, F_a


class LightGCN:
    """传播算子预计算的 LightGCN。

    F = (E0+E1+E2)/3 对 E0 是线性映射：
      F_u = M_uu·E0_u + M_ua·E0_a，M_uu=(I+ÃÃᵀ)/3，M_ua=Ã/3
      F_a = M_au·E0_u + M_aa·E0_a，M_au=Ãᵀ/3，M_aa=(I+ÃᵀÃ)/3
    反向传播即转置映射（线性），两步即得精确梯度，训练全程无需逐层传播。
    """

    def __init__(self, init_user: np.ndarray, init_ad: np.ndarray, rng: np.random.Generator):
        self.emb_dim = C.GRAPH_DIM // 2
        self.E0_u = rng.normal(0, 0.3, size=(C.N_USERS, self.emb_dim))
        self.E0_a = rng.normal(0, 0.3, size=(C.N_ADS, self.emb_dim))
        # 初始特征注入（投影后叠加，让特征进入图传播）
        self.E0_u += init_user @ rng.normal(0, 0.05, size=(init_user.shape[1], self.emb_dim))
        self.E0_a += init_ad @ rng.normal(0, 0.05, size=(init_ad.shape[1], self.emb_dim))
        self.A = None
        self._ops = None

    def set_adjacency(self, A: np.ndarray) -> None:
        self.A = A
        AA = A @ A.T
        ATA = A.T @ A
        inv = 1.0 / (C.GRAPH_LAYERS + 1)
        self._ops = {
            "M_uu": (np.eye(C.N_USERS) + AA) * inv, "M_ua": A * inv,
            "M_au": A.T * inv, "M_aa": (np.eye(C.N_ADS) + ATA) * inv,
        }

    def embed_all(self):
        ops = self._ops
        F_u = ops["M_uu"] @ self.E0_u + ops["M_ua"] @ self.E0_a
        F_a = ops["M_au"] @ self.E0_u + ops["M_aa"] @ self.E0_a
        return F_u, F_a

    def bpr_step(self, u_idx: np.ndarray, pos_idx: np.ndarray, neg_idx: np.ndarray,
                 lr: float, reg: float):
        """BPR 一步：对 (u, pos, neg) 三元组做精确全梯度更新（小批量调试用）。"""
        ops = self._ops
        F_u, F_a = self.embed_all()
        s = (F_u[u_idx] * (F_a[pos_idx] - F_a[neg_idx])).sum(axis=1)
        # BPR 损失采用 sum 约定（与 LightGCN 原论文一致）：dL/ds = σ(s) − 1
        coef = 1.0 / (1.0 + np.exp(np.clip(s, -30, 30))) - 1.0
        gF_u = np.zeros_like(F_u)
        gF_a = np.zeros_like(F_a)
        g_pos = coef[:, None] * F_u[u_idx]
        np.add.at(gF_u, u_idx, coef[:, None] * (F_a[pos_idx] - F_a[neg_idx]))
        np.add.at(gF_a, pos_idx, g_pos)
        np.add.at(gF_a, neg_idx, -g_pos)
        # 线性映射的反向 = 转置映射
        gE0_u = ops["M_uu"] @ gF_u + ops["M_ua"] @ gF_a
        gE0_a = ops["M_au"] @ gF_u + ops["M_aa"] @ gF_a
        self.E0_u -= lr * (gE0_u + reg * self.E0_u)
        self.E0_a -= lr * (gE0_a + reg * self.E0_a)
        return float(np.log(1 + np.exp(-s)).mean())

    def bpr_epoch(self, u_pos: np.ndarray, a_pos: np.ndarray, rng: np.random.Generator,
                  lr: float, reg: float) -> float:
        """一个 epoch：本 epoch 内共享同一份图嵌入（LightGCN 常见近似），
        多个小批量累积梯度后做一次精确反向传播与更新。"""
        ops = self._ops
        F_u, F_a = self.embed_all()
        gF_u = np.zeros_like(F_u)
        gF_a = np.zeros_like(F_a)
        n_clicks = len(u_pos)
        perm = rng.permutation(n_clicks)
        steps = max(1, n_clicks // C.GRAPH_EMB_BATCH)
        total_loss = 0.0
        for st in range(steps):
            idx = perm[st * C.GRAPH_EMB_BATCH:(st + 1) * C.GRAPH_EMB_BATCH]
            u_b, p_b = u_pos[idx], a_pos[idx]
            n_b = rng.integers(0, C.N_ADS, size=len(u_b))
            s = (F_u[u_b] * (F_a[p_b] - F_a[n_b])).sum(axis=1)
            coef = 1.0 / (1.0 + np.exp(np.clip(s, -30, 30))) - 1.0
            # 数值安全的 log(1+e^{-s}) = max(−s,0) + log1p(e^{−|s|})
            total_loss += float((np.maximum(-s, 0) + np.log1p(np.exp(-np.abs(s)))).mean())
            g_pos = coef[:, None] * F_u[u_b]
            np.add.at(gF_u, u_b, coef[:, None] * (F_a[p_b] - F_a[n_b]))
            np.add.at(gF_a, p_b, g_pos)
            np.add.at(gF_a, n_b, -g_pos)
        gE0_u = ops["M_uu"] @ gF_u + ops["M_ua"] @ gF_a
        gE0_a = ops["M_au"] @ gF_u + ops["M_aa"] @ gF_a
        self.E0_u -= lr * (gE0_u + reg * self.E0_u)
        self.E0_a -= lr * (gE0_a + reg * self.E0_a)
        # 嵌入范数裁剪：防止 BPR 发散
        self._clip_norms(3.0)
        return total_loss / steps

    def _clip_norms(self, max_norm: float) -> None:
        for E in (self.E0_u, self.E0_a):
            norms = np.linalg.norm(E, axis=1, keepdims=True)
            scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
            E *= scale


def train(bundle, rng) -> dict:
    tl = bundle.train_logs
    A = build_adjacency(tl)
    model = LightGCN(bundle.feats["init_user"], bundle.feats["init_ad"], rng)
    model.set_adjacency(A)

    click_mask = tl["click"] == 1
    u_pos = tl["user_id"][click_mask]
    a_pos = tl["ad_id"][click_mask]
    n_clicks = len(u_pos)
    loss_curve = []
    for epoch in range(C.GRAPH_EMB_EPOCHS):
        # 线性衰减学习率：前期大步长快速收敛，后期稳定
        lr_ep = C.GRAPH_EMB_LR * (1.0 - epoch / C.GRAPH_EMB_EPOCHS)
        loss_curve.append(round(model.bpr_epoch(u_pos, a_pos, rng, lr_ep, C.GRAPH_REG), 6))

    F_u, F_a = model.embed_all()

    # 链接预测评估：测试集 (user, ad) 对，score = dot(F_u, F_a)
    te = bundle.test_logs
    scores = (F_u[te["user_id"]] * F_a[te["ad_id"]]).sum(axis=1)
    link_auc = M.auc(te["click"], scores)
    pos_mean = float(scores[te["click"] == 1].mean()) if (te["click"] == 1).any() else 0.0
    neg_mean = float(scores[te["click"] == 0].mean()) if (te["click"] == 0).any() else 0.0

    stats = {
        "n_users": C.N_USERS, "n_ads": C.N_ADS,
        "n_train_pairs": int(np.unique(np.stack([tl["user_id"], tl["ad_id"]]), axis=1).shape[1]),
        "n_clicks": int(n_clicks),
        "avg_degree_user": float(A.sum(axis=1).mean()),
        "avg_degree_ad": float(A.sum(axis=0).mean()),
        "link_pred": {"auc": round(link_auc, 4), "pos_mean": round(pos_mean, 4),
                      "neg_mean": round(neg_mean, 4)},
        "loss_curve": loss_curve,
    }
    return {"user_emb": F_u, "ad_emb": F_a, "stats": stats}


def similar_index(emb: np.ndarray):
    """余弦相似索引（行列均已归一化）。"""
    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return norm @ norm.T
