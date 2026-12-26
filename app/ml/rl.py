"""强化学习智能出价：Q-learning 广告主出价策略。

业务含义（广告主优化侧）：广告主的出价决定曝光与成本。把竞价市场建模
为序贯决策过程 —— 状态 = (曝光份额, ROI)，动作 = 出价倍率，奖励 = 单次
曝光的期望利润（eCPM 口径：期望转化价值 − 二价支付），用 Q-learning
学出比"固定倍率"更优的出价策略（ROI 约束下的收益最大化）。

建模说明：广告主优化的是期望利润，故奖励取期望值口径（期望转化价值
= pCTR×pCVR×v），不做单次转化的彩票采样——这与业界 oCPM 出价产品的
建模一致，也让 Q 学习在有限交互样本下稳定收敛。

市场模型：竞争对手出价随我方激进程度反应（重复拍卖对抗性）：
market = 6 + 0.3·bid + U(0,12)，我方出价高于市场价即获胜（GSP 二价
近似：按市场价支付）。该参数下利润在 1.1× 附近达到内部最优。
"""
import time

import numpy as np

from app import config as C

ACTIONS = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.6])   # 出价倍率
BASE_BID = 25.0
CONV_VALUE = 2.0          # 单次转化价值（与每次曝光成本同量级，保证出价权衡有意义）
P_CTR = 0.05
P_CVR = 0.25
EXP_VALUE = P_CTR * P_CVR * CONV_VALUE    # 每次获胜曝光的期望转化价值
PAYMENT_RATIO = 0.8       # 二价支付 ≈ 市场价 × 0.8

STATE_LABELS = [f"{s}曝光×{r}ROI"
                for s in ["低", "中", "高"]
                for r in ["低", "中", "高"]]


def _market(rng: np.random.Generator, bid: float) -> float:
    return 6.0 + 0.35 * bid + rng.uniform(0, 12)


def _state(imp_share: float, roi: float) -> int:
    si = 0 if imp_share < 0.3 else (1 if imp_share < 0.6 else 2)
    ri = 0 if roi < 1.0 else (1 if roi < 2.0 else 2)
    return si * 3 + ri


def run_episode(rng: np.random.Generator, act_fn, q=None, alpha=None, gamma=None,
                eps=None, train: bool = False, n_steps: int = None) -> tuple:
    """一个 episode：24 次曝光竞价。返回 (总利润, 期望转化数, 总支付, 奖励序列)。"""
    n_steps = n_steps or C.RL_EPISODE_LEN
    wins = 0
    profit = 0.0
    gmv = 0.0
    spend = 0.0
    rewards = []
    for step in range(1, n_steps + 1):
        imp_share = wins / step
        roi = gmv / max(spend, 1e-9)
        s = _state(imp_share, roi)
        a = act_fn(s)
        if train and rng.random() < eps:
            a = int(rng.integers(0, len(ACTIONS)))
        bid = BASE_BID * ACTIONS[a]
        market = _market(rng, bid)
        r = 0.0
        if bid > market:
            wins += 1
            payment = market * PAYMENT_RATIO / 1000.0
            spend += payment
            gmv += EXP_VALUE                       # 期望口径（分数转化）
            r = EXP_VALUE - payment                # 期望利润
        profit += r
        rewards.append(r)
        if train and q is not None:
            s2 = _state(wins / step, gmv / max(spend, 1e-9))
            q[s, a] += alpha * (r + gamma * q[s2].max() - q[s, a])
    return profit, gmv / CONV_VALUE, spend, rewards


def _eval_policy(act_fn, n_eps: int = 300) -> dict:
    """配对评估：所有策略面对完全相同的竞价序列（同 seed 同随机流），
    共享噪声在策略对比中被抵消，比较稳健。"""
    profits = []
    for ep in range(n_eps):
        rng_ep = np.random.default_rng(9000 + ep)   # 每个 episode 固定随机流
        p, c, sp, _ = run_episode(rng_ep, act_fn)
        profits.append((p, c, sp))
    profits = np.array(profits)
    return {
        "profit": round(float(profits[:, 0].mean()), 4),
        "roi": round(float(profits[:, 1].mean() * CONV_VALUE / max(profits[:, 2].mean(), 1e-9)), 4),
        "conversions": round(float(profits[:, 1].mean()), 4),
        "spend": round(float(profits[:, 2].mean()), 4),
    }


def train(bundle, rng: np.random.Generator, episodes: int = None,
          target_roi: float = None, budget: float = None) -> dict:
    t0 = time.perf_counter()
    episodes = int(np.clip(episodes or C.RL_EPISODES, 100, 800))
    # 乐观初始化：鼓励早期系统性探索（解决零初始化的悲观偏差）
    q = np.full((9, len(ACTIONS)), 0.05)
    alpha = C.RL_ALPHA
    gamma = C.RL_GAMMA
    curve = []
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / episodes)
        def _act(s, _q=q):
            return int(np.argmax(_q[s]))
        p, c, sp, rewards = run_episode(rng, _act, q=q, alpha=alpha, gamma=gamma,
                                        eps=eps, train=True)
        if ep % max(1, episodes // 40) == 0 or ep == episodes - 1:
            curve.append({"episode": ep, "avg_reward": round(float(np.mean(rewards)), 5),
                          "eps": round(eps, 3)})

    greedy = [int(np.argmax(q[s])) for s in range(9)]
    learned = _eval_policy(lambda s: greedy[s])
    fixed = []
    for m in (0.75, 1.0, 1.6):
        a = int(np.argmin(np.abs(ACTIONS - m)))
        fixed.append({"mult": m, **_eval_policy(lambda s, _a=a: _a)})
    passed = learned["profit"] >= next(f["profit"] for f in fixed if f["mult"] == 1.0)
    return {
        "states": STATE_LABELS,
        "actions": [float(a) for a in ACTIONS],
        "q": [[round(float(v), 4) for v in row] for row in q],
        "greedy": greedy,
        "curve": curve,
        "eval": {"learned": learned, "fixed": fixed},
        "config": {"episodes": episodes, "steps": C.RL_EPISODE_LEN, "alpha": alpha,
                   "gamma": gamma, "target_roi": target_roi or C.RL_TARGET_ROI,
                   "budget": budget},
        "passed_gate": bool(passed),
        "time_ms": int((time.perf_counter() - t0) * 1000),
    }
