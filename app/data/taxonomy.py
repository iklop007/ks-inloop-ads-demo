"""品类 / 兴趣 / 价格带等业务词典（快手直播电商风格）。"""

CATEGORIES = [
    {"id": 0, "name": "美妆个护", "group": [0.70, 0.10, 0.10, 0.10], "price_band": "中"},
    {"id": 1, "name": "食品饮料", "group": [0.10, 0.60, 0.10, 0.20], "price_band": "低"},
    {"id": 2, "name": "服饰鞋包", "group": [0.60, 0.20, 0.10, 0.10], "price_band": "中"},
    {"id": 3, "name": "家居日用", "group": [0.10, 0.60, 0.20, 0.10], "price_band": "低"},
    {"id": 4, "name": "数码家电", "group": [0.10, 0.10, 0.60, 0.20], "price_band": "高"},
    {"id": 5, "name": "母婴玩具", "group": [0.10, 0.70, 0.10, 0.10], "price_band": "中"},
    {"id": 6, "name": "运动户外", "group": [0.10, 0.10, 0.30, 0.50], "price_band": "中"},
    {"id": 7, "name": "珠宝文玩", "group": [0.30, 0.10, 0.10, 0.50], "price_band": "高"},
]

INTEREST_GROUPS = [
    {"id": 0, "name": "颜值悦己"},
    {"id": 1, "name": "家庭生活"},
    {"id": 2, "name": "科技数码"},
    {"id": 3, "name": "兴趣收藏"},
]

CITY_TIERS = ["一线城市", "新一线城市", "三线及以下"]

AGE_BUCKETS = ["18-24", "25-30", "31-40", "41-50", "50+"]

SCENES = [{"id": 0, "name": "短视频", "cvr_boost": 0.0}, {"id": 1, "name": "直播间", "cvr_boost": 0.8}]

PRICE_BAND_IDX = {"低": 0, "中": 1, "高": 2}


def category_group_vec(cat_id: int):
    return CATEGORIES[cat_id]["group"]


def category_name(cat_id: int) -> str:
    return CATEGORIES[cat_id]["name"]
