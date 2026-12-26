"""博弈论（流量侧）：GSP 广义第二价格拍卖 + 纳什均衡 + VCG 对比。

业务含义：广告流量如何定价与分配？GSP 是快手等平台的标准拍卖机制。
- 任意出价：真实竞价者的出价组合 → 分配/支付/效用
- 纳什均衡：最佳响应迭代求解（各竞价者单方面无法改进出价）
- VCG：理论最优机制（说真话是占优策略），作为收益/福利基准
"""
import numpy as np

from app import config as C


def _allocate(bids: np.ndarray, slots_ctr: np.ndarray, reserve: float):
    """按出价降序分配坑位，返回 [(竞价者, 坑位, 每次点击支付)]。"""
    order = np.argsort(-bids)
    k = len(slots_ctr)
    alloc = []
    for pos, i in enumerate(order[:k]):
        pay = bids[order[pos + 1]] if pos + 1 < len(order) else reserve
        alloc.append((int(i), pos, float(pay)))
    return alloc


def _utility(i: int, bids: np.ndarray, values: np.ndarray,
             slots_ctr: np.ndarray, reserve: float) -> float:
    for j, pos, pay in _allocate(bids, slots_ctr, reserve):
        if j == i:
            return slots_ctr[pos] * (values[i] - pay)
    return 0.0


def _best_response(i: int, bids: np.ndarray, values: np.ndarray,
                   slots_ctr: np.ndarray, reserve: float, grid_step: float = 0.5):
    best_u = _utility(i, bids, values, slots_ctr, reserve)
    best_bid = bids[i]
    for cand in np.arange(0.0, max(bids.max(), values.max()) * 1.5 + grid_step, grid_step):
        b2 = bids.copy()
        b2[i] = cand
        u = _utility(i, b2, values, slots_ctr, reserve)
        if u > best_u + 1e-9:
            best_u, best_bid = u, cand
    return float(best_bid), best_u


def solve_gsp(bidders: list[dict], slots_ctr=None, reserve: float = 3.0,
              eps: float = 0.3, max_rounds: int = None) -> dict:
    """GSP：任意出价 → 最佳响应迭代求纳什均衡 → VCG 基准对比。"""
    max_rounds = max_rounds or C.NASH_MAX_ROUNDS
    slots_ctr = np.asarray(slots_ctr if slots_ctr is not None
                           else np.linspace(1.0, 0.5, C.GSP_SLOTS))
    values = np.array([b["value"] for b in bidders], dtype=np.float64)
    bids = np.array([b.get("bid", b["value"]) for b in bidders], dtype=np.float64)
    n = len(bidders)

    def summarize(b: np.ndarray) -> dict:
        alloc = _allocate(b, slots_ctr, reserve)
        allocation = [{"bidder": j, "slot": pos, "payment": round(pay, 3)}
                      for j, pos, pay in alloc]
        utilities = [round(_utility(i, b, values, slots_ctr, reserve), 3) for i in range(n)]
        revenue = sum(slots_ctr[pos] * pay for _, pos, pay in alloc)
        welfare = sum(slots_ctr[pos] * values[j] for j, pos, _ in alloc)
        return {"bids": [round(float(x), 3) for x in b],
                "allocation": allocation,
                "utilities": utilities,
                "revenue": round(float(revenue), 3),
                "welfare": round(float(welfare), 3)}

    # 任意出价
    arbitrary = summarize(bids.copy())

    # 最佳响应迭代求纳什均衡
    b_cur = bids.copy()
    bid_trace = [[round(float(x), 2) for x in b_cur]]
    rounds = 0
    for rnd in range(max_rounds):
        rounds = rnd + 1
        changed = False
        for i in np.random.default_rng(7 + rnd).permutation(n):
            nb, _ = _best_response(i, b_cur, values, slots_ctr, reserve)
            if abs(nb - b_cur[i]) > eps:
                b_cur[i] = nb
                changed = True
        bid_trace.append([round(float(x), 2) for x in b_cur])
        if not changed:
            break
    # 验证：每个竞价者单方面偏离无法提升效用
    verified = True
    for i in range(n):
        _, best_u = _best_response(i, b_cur, values, slots_ctr, reserve, grid_step=0.25)
        if best_u > _utility(i, b_cur, values, slots_ctr, reserve) + 1e-6:
            verified = False
            break
    nash = summarize(b_cur)
    nash.update({"converged": rounds < max_rounds, "verified": verified,
                 "rounds": rounds, "bid_trace": bid_trace})

    # VCG（说真话是占优策略）：p_s = Σ_{j=s+1..k+1} v_(j)·(q_{j−1}−q_j) / q_s
    order = np.argsort(-values)
    k = len(slots_ctr)
    qq = np.concatenate([slots_ctr, [0.0]])                    # q_1..q_k, 0
    vv = np.concatenate([values[order], [reserve]])            # v_(1)..v_(n), 保留价
    vcg_pay = {}
    for s in range(min(k, n)):
        p = sum(vv[j] * (qq[j - 1] - qq[j]) for j in range(s + 1, k + 1)) / qq[s]
        vcg_pay[int(order[s])] = float(p)
    alloc_v = _allocate(values.copy(), slots_ctr, reserve)
    util_v = []
    for j, pos, _ in alloc_v:
        util_v.append(round(float(slots_ctr[pos] * (values[j] - vcg_pay.get(j, 0.0))), 3))
    util_v += [0.0] * (n - len(util_v))
    vcg = {
        "bids": [round(float(v), 3) for v in values],
        "allocation": [{"bidder": j, "slot": pos,
                        "payment": round(vcg_pay.get(j, 0.0), 3)} for j, pos, _ in alloc_v],
        "utilities": util_v,
        "revenue": round(float(sum(slots_ctr[pos] * vcg_pay.get(j, 0.0)
                                   for j, pos, _ in alloc_v)), 3),
        "welfare": round(float(sum(slots_ctr[pos] * values[j] for j, pos, _ in alloc_v)), 3),
    }
    rev_gap = abs(nash["revenue"] - vcg["revenue"]) / max(vcg["revenue"], 1e-9)

    return {
        "slots": [round(float(q), 3) for q in slots_ctr],
        "reserve": reserve,
        "arbitrary": arbitrary,
        "nash": nash,
        "vcg": vcg,
        "comparison": [
            {"mechanism": "任意出价", "revenue": arbitrary["revenue"],
             "welfare": arbitrary["welfare"]},
            {"mechanism": "GSP纳什均衡", "revenue": nash["revenue"],
             "welfare": nash["welfare"]},
            {"mechanism": "VCG基准", "revenue": vcg["revenue"],
             "welfare": vcg["welfare"]},
        ],
        "rev_gap_pct": round(float(rev_gap), 4),
    }
