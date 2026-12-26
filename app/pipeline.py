"""模型构建流水线：按依赖顺序构建全部模块，原子发布 bundle。

模块导入全部延迟到函数内，构建错误被捕获进 status，可重试。
"""
from dataclasses import dataclass, field

import numpy as np

from app import config as C
from app import state


@dataclass
class BuildBundle:
    """一次完整构建的产物（只读，构建完成后原子发布）。"""
    version: int
    seed: int
    dataset_sha: str
    # 数据
    users: list[dict] = field(default_factory=list)
    ads: list[dict] = field(default_factory=list)
    merchants: list[dict] = field(default_factory=list)
    taxonomy: dict = field(default_factory=dict)
    # 日志（numpy 结构）
    train_logs: dict = field(default_factory=dict)   # {user_id, ad_id, day, hour, scene, click, convert, cost, gmv}
    test_logs: dict = field(default_factory=dict)
    source_rows: dict = field(default_factory=dict)
    contents: list = field(default_factory=list)     # 内容源域物料
    # 特征与图
    user_feats: np.ndarray | None = None             # (N_USERS, USER_DIM)
    ad_feats: np.ndarray | None = None               # (N_ADS, AD_TAB_DIM-1)
    feats: dict = field(default_factory=dict)        # 特征装配全套（含按行装配辅助数组）
    ad_latents: dict = field(default_factory=dict)   # ad_id -> 8×8×3 潜在图案
    graph_user_emb: np.ndarray | None = None         # (N_USERS, GRAPH_DIM//2)
    graph_ad_emb: np.ndarray | None = None           # (N_ADS, GRAPH_DIM//2)
    graph_stats: dict = field(default_factory=dict)
    # 图片
    ad_images: dict = field(default_factory=dict)    # ad_id -> png bytes
    # 模型
    ranker: dict = field(default_factory=dict)       # 权重 + 指标 + 校准 + 重要性 + 消融
    transfer: dict = field(default_factory=dict)
    multimodal: dict = field(default_factory=dict)
    diffusion: dict = field(default_factory=dict)    # 模型 + 训练信息 + 生成函数引用
    rl: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)


def _step(name: str, fn):
    t0 = state.now_ms()
    state.STATE.build.start_step(name)
    try:
        result = fn()
        state.STATE.build.finish_step(name, state.now_ms() - t0, ok=True)
        return result
    except Exception as e:  # 构建错误向上抛，由 build_all 统一记录
        state.STATE.build.finish_step(name, state.now_ms() - t0, ok=False, error=f"{type(e).__name__}: {e}")
        raise


def build_all(seed: int) -> BuildBundle:
    from app.data import generator
    from app.ml import features, graph, ranker
    from app.ml import transfer as transfer_mod
    from app.ml import multimodal as multimodal_mod
    from app.ml import diffusion as diffusion_mod
    from app.ml import rl as rl_mod
    from app.llm import engine as llm_engine
    from app.creative import service as creative_svc

    rng = np.random.default_rng(seed)

    bundle = BuildBundle(version=0, seed=seed, dataset_sha="")
    C.SEED = seed  # 全局生效，保证各模块 rng 一致

    # 1. 数据
    data = _step("生成合成数据", lambda: generator.generate(seed))
    bundle.users = data["users"]
    bundle.ads = data["ads"]
    bundle.merchants = data["merchants"]
    bundle.taxonomy = data["taxonomy"]
    bundle.train_logs = data["train_logs"]
    bundle.test_logs = data["test_logs"]
    bundle.source_rows = data["source_rows"]
    bundle.contents = data["contents"]
    bundle.dataset_sha = data["dataset_sha"]
    bundle.ad_images = data["ad_images"]
    bundle.ad_latents = data["ad_latents"]

    # 2. 特征
    feats = _step("特征工程", lambda: features.build(bundle))
    bundle.feats = feats
    bundle.user_feats = feats["user_feats"]
    bundle.ad_feats = feats["ad_feats"]

    # 3. 图学习
    g = _step("图学习 LightGCN", lambda: graph.train(bundle, rng))
    bundle.graph_user_emb = g["user_emb"]
    bundle.graph_ad_emb = g["ad_emb"]
    bundle.graph_stats = g["stats"]

    # 4. 精排
    rk = _step("精排模型 ESMM", lambda: ranker.train(bundle, rng))
    bundle.ranker = rk

    # 5. 迁移学习
    bundle.transfer = _step("迁移学习实验", lambda: transfer_mod.run(bundle, rng))

    # 6. 多模态
    bundle.multimodal = _step("多模态对照实验", lambda: multimodal_mod.run(bundle, rng))

    # 7. 扩散模型
    bundle.diffusion = _step("扩散模型 DDPM", lambda: diffusion_mod.train_and_wrap(bundle, rng))

    # 8. 强化学习
    bundle.rl = _step("RL 出价智能体", lambda: rl_mod.train(bundle, rng))

    # 9. LLM 创意引擎
    bundle.llm = _step("LLM 创意引擎", lambda: llm_engine.build(bundle, rng))

    # 10. 创意组合服务（预热评分器）
    _step("创意组合服务", lambda: creative_svc.warmup(bundle, rng))

    return bundle


def start_build(seed: int | None = None) -> bool:
    """启动后台构建。已在构建中返回 False。"""
    st = state.STATE.build
    if st.building:
        return False
    seed = seed if seed is not None else C.SEED
    st.begin_build(seed)

    def _run() -> None:
        try:
            bundle = build_all(seed)
            bundle.version = st.bundle_version + 1
            state.STATE.bundle = bundle
            with st.lock:
                st.bundle_version = bundle.version
                st.ready = True
                st.building = False
                st.error = None
            state.feed_cache_clear()
        except Exception as e:
            import traceback
            traceback.print_exc()
            st.finish_build(ok=False, error=f"{type(e).__name__}: {e}")

    t = __import__("threading").Thread(target=_run, daemon=True, name="build-pipeline")
    state.STATE.build_thread = t
    t.start()
    return True
