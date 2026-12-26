"""博弈论（生态侧）：平台 / 用户 / 广告主三方流量生态博弈。

业务含义（内循环广告核心矛盾）：广告加载率 f 越高平台短期收益越大，
但伤害用户体验与留存，也挤压广告主剩余。三方诉求不同：
- 平台（近视）：最大化广告收益 R(f)
- 用户：最大化体验留存 U(f)
- 社会最优：最大化总福利 W(f) = R + U + 广告主剩余
扫描 f ∈ [0, 0.6]，给出三种最优加载率及其分歧——这是广告流量治理的
博弈论解释：短期收益与长期生态的取舍。
"""
import numpy as np


def solve(params: dict | None = None) -> dict:
    p = dict(params or {})
    ecpm0 = p.get("ecpm0", 1.0)          # 广告基础单价
    fatigue = p.get("fatigue", 1.2)      # 广告疲劳系数
    a = p.get("retention_a", 0.7)        # 留存线性损失
    b = p.get("retention_b", 0.8)        # 留存二次损失
    content_value = p.get("content_value", 0.6)
    s0 = p.get("advertiser_s0", 0.5)     # 广告主单位剩余

    fs = np.linspace(0, 0.6, 121)
    platform_rev = ecpm0 * fs * (1 - fatigue * fs)
    retention = 1 - a * fs - b * fs ** 2
    user_utility = content_value + retention
    advertiser_surplus = s0 * fs * (1 - 0.8 * fs)
    welfare = platform_rev + user_utility + advertiser_surplus
    advertisers_active = 1 - 0.9 * fs

    i_myopic = int(np.argmax(platform_rev))
    i_retention = int(np.argmax(user_utility))
    i_social = int(np.argmax(welfare))

    return {
        "points": [{
            "f": round(float(fs[i]), 4),
            "platform_rev": round(float(platform_rev[i]), 4),
            "retention": round(float(retention[i]), 4),
            "user_utility": round(float(user_utility[i]), 4),
            "user_surplus": round(float(user_utility[i] - content_value), 4),
            "advertisers_active": round(float(advertisers_active[i]), 4),
            "advertiser_surplus": round(float(advertiser_surplus[i]), 4),
            "welfare": round(float(welfare[i]), 4),
        } for i in range(len(fs))],
        "optima": {
            "f_myopic": round(float(fs[i_myopic]), 4),
            "f_retention": round(float(fs[i_retention]), 4),
            "f_social": round(float(fs[i_social]), 4),
        },
        "party_utilities_at": {
            "f_myopic": _at(fs, i_myopic, platform_rev, user_utility, advertiser_surplus, welfare),
            "f_social": _at(fs, i_social, platform_rev, user_utility, advertiser_surplus, welfare),
            "f_retention": _at(fs, i_retention, platform_rev, user_utility, advertiser_surplus, welfare),
        },
        "params": {"ecpm0": ecpm0, "fatigue": fatigue, "retention_a": a,
                   "retention_b": b, "content_value": content_value, "advertiser_s0": s0},
    }


def _at(fs, i, rev, uu, asur, wel):
    return {
        "f": round(float(fs[i]), 4),
        "platform_rev": round(float(rev[i]), 4),
        "user_utility": round(float(uu[i]), 4),
        "advertiser_surplus": round(float(asur[i]), 4),
        "welfare": round(float(wel[i]), 4),
    }
