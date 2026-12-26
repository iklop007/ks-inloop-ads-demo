"""全局配置：数据规模、特征维度、模型超参、耗时预算旋钮。

所有随机性都锚定在 seed 上，同 seed 启动结果完全可复现。
"""
import os

# ---------- 随机种子 ----------
SEED = int(os.environ.get("DEMO_SEED", "42"))

# ---------- 数据规模 ----------
N_USERS = 600
N_MERCHANTS = 60
N_ADS = 240                    # 60 商家 × 4 广告
N_IMPRESSIONS = 60_000
TRAIN_RATIO = 0.7              # 42000 / 18000
N_SOURCE_ROWS = 15_000         # 迁移学习源域（内容推荐）样本
N_DAYS = 7
N_HOURS = 24

# ---------- 特征维度（与 features.py / generator.py 保持一致）----------
USER_DIM = 16      # 年龄桶5 + 性别1 + 城市线级3 + 设备1 + 活跃度1 + 价格敏感1 + 兴趣超组4
AD_TAB_DIM = 14    # 价格1 + 折扣1 + 质量1 + 出价1 + 场景1 + 品类one-hot8 + 时段1（时段为请求上下文）
TEXT_DIM = 16      # 文本 n-gram 哈希嵌入
IMG_DIM = 16       # 图像颜色直方 + 统计特征
GRAPH_DIM = 16     # LightGCN 图嵌入（用户8 + 广告8）
CROSS_DIM = 7      # 交叉特征（兴趣×品类亲和、价格匹配、活跃×场景等）
FEAT_DIM = USER_DIM + AD_TAB_DIM + TEXT_DIM + IMG_DIM + GRAPH_DIM + CROSS_DIM  # 85
X_DIM = FEAT_DIM + 1                     # 86：+1 维常数特征（归因时作为 bias）
TABULAR_DIM = USER_DIM + AD_TAB_DIM + CROSS_DIM                                # 37

# ---------- 精排模型（ESMM）----------
RANKER_SHARED = 32
RANKER_HEAD = 16
RANKER_EPOCHS = int(os.environ.get("DEMO_RANKER_EPOCHS", "25"))
RANKER_BATCH = 256
RANKER_LR = 1.5e-3
RANKER_CVR_WEIGHT = 1.0       # ESMM 中 CVR 任务权重

# ---------- 在线学习 ----------
ONLINE_LR = 0.05
FEED_N = 8                    # 每屏广告数
ONLINE_LR_SKIP = 0.01        # 跳过（全负样本）更新学习率
FEED_CANDIDATE_POOL = 60      # 召回候选池大小
REQUEST_CACHE_MAX = 200

# ---------- 图学习（LightGCN）----------
GRAPH_LAYERS = 2
GRAPH_EMB_EPOCHS = int(os.environ.get("DEMO_GRAPH_EPOCHS", "250"))
GRAPH_EMB_BATCH = 512
GRAPH_EMB_LR = 0.012
GRAPH_BPR_NEG = 4
GRAPH_REG = 1e-4

# ---------- 迁移学习 ----------
TRANSFER_SOURCE_EPOCHS = int(os.environ.get("DEMO_TRANSFER_EPOCHS", "12"))
TRANSFER_TARGET_EPOCHS = 40
TRANSFER_SIZES = [500, 1000, 2000, 4000, 8000]
TRANSFER_SEEDS = 2            # 每个档位的重复实验次数（均值±区间）

# ---------- 多模态对照实验 ----------
MM_EPOCHS = 12
MM_BATCH = 1024

# ---------- Diffusion（迷你 DDPM）----------
DIFF_T = 50                   # 扩散步数
DIFF_IMG = 8                  # 潜在空间 8×8×3
DIFF_EMB = 16                 # 时间步正弦嵌入
DIFF_HIDDEN = 96
DIFF_TRAIN_STEPS = int(os.environ.get("DEMO_DIFFUSION_STEPS", "1200"))
DIFF_BATCH = 64
DIFF_DATASET = 600
DIFF_LR = 1e-3
DIFF_OUT = 32                 # 输出 PNG 尺寸 32×32

# ---------- RL 出价智能体 ----------
RL_STATES_IMPR_SHARE = 3      # 曝光份额档位
RL_STATES_ROI = 3             # ROI 档位
RL_ACTIONS = 6                # 出价倍率 0.5 / 0.7 / 0.9 / 1.1 / 1.3 / 1.6
RL_EPISODES = int(os.environ.get("DEMO_RL_EPISODES", "800"))
RL_EPISODE_LEN = 24
RL_ALPHA = 0.25
RL_GAMMA = 0.8
RL_TARGET_ROI = 1.2

# ---------- 博弈论 ----------
GSP_SLOTS = 3
GSP_N_BIDDERS = 6
NASH_MAX_ROUNDS = 100

# ---------- 图片服务 ----------
IMG_STORE_CAP = 300           # 生成图缓存上限（先进先出淘汰）
