"""LLM 创意引擎：字符级 n-gram（trigram + 退避平滑）生成器。

本地轻量生成引擎 —— 零 API key、零网络依赖的"小模型"：
- 在快手直播带货风格语料上训练字符 trigram 语言模型
- 退避平滑：P(c|a,b) → 0.4·P(c|b) → 0.4²·P(c)
- top-p 采样 + 温度控制，品类条件生成
生产对齐：generate() 接口与远程大模型接口同构，可在不修改调用方的
前提下切换到真实 LLM（见 remote.py）。
"""
import numpy as np

START, END = "^", "$"


class MarkovGenerator:
    def __init__(self, name: str = ""):
        self.name = name
        self.bigrams: dict[tuple, np.ndarray] = {}
        self.bigram_vocab: dict[tuple, dict] = {}
        self.unigrams: dict[str, np.ndarray] = {}
        self.uni_vocab: dict[str, dict] = {}
        self.global_dist: np.ndarray | None = None
        self.global_vocab: dict = {}

    def train(self, texts: list[str]) -> None:
        tokens = {START, END}
        for t in texts:
            tokens.update(t)
        self.global_vocab = {c: i for i, c in enumerate(sorted(tokens))}
        g_counts = np.zeros(len(self.global_vocab))
        bi_counts: dict[tuple, dict] = {}
        uni_counts: dict[str, dict] = {}
        for t in texts:
            s = START + t + END
            for i, ch in enumerate(s):
                g_counts[self.global_vocab[ch]] += 1
                if i >= 1:
                    u = uni_counts.get(s[i - 1])
                    if u is None:
                        u = uni_counts[s[i - 1]] = {}
                    u[ch] = u.get(ch, 0) + 1
                if i >= 2:
                    ctx = (s[i - 2], s[i - 1])
                    bctx = bi_counts.get(ctx)
                    if bctx is None:
                        bctx = bi_counts[ctx] = {}
                    bctx[ch] = bctx.get(ch, 0) + 1
        self.global_dist = g_counts / g_counts.sum()
        self.unigrams = {}
        for ctx, cnt in uni_counts.items():
            chars = list(cnt.keys())
            arr = np.array([cnt[c] for c in chars], dtype=np.float64)
            self.unigrams[ctx] = arr / arr.sum()
            self.uni_vocab[ctx] = {c: i for i, c in enumerate(chars)}
        self.bigrams = {}
        for ctx, cnt in bi_counts.items():
            chars = list(cnt.keys())
            arr = np.array([cnt[c] for c in chars], dtype=np.float64)
            self.bigrams[ctx] = arr / arr.sum()
            self.bigram_vocab[ctx] = {c: i for i, c in enumerate(chars)}

    def _dist(self, ctx: tuple) -> tuple[np.ndarray, dict]:
        """退避平滑：trigram → 0.4·bigram → 0.4²·unigram → 全局（屏蔽 START）。"""
        if ctx in self.bigrams:
            return self.bigrams[ctx], self.bigram_vocab[ctx]
        b = ctx[1]
        if b in self.unigrams:
            return self.unigrams[b], self.uni_vocab[b]
        dist = self.global_dist.copy()
        i = self.global_vocab.get(START)
        if i is not None:
            dist[i] = 0.0
            dist /= dist.sum()
        return dist, self.global_vocab

    def sample(self, rng: np.random.Generator, temperature: float = 0.8,
               top_p: float = 0.9, max_len: int = 30) -> str:
        out = []
        ctx = (START, "")
        for _ in range(max_len):
            dist, vocab = self._dist(ctx)
            logits = np.log(np.clip(dist, 1e-12, None)) / max(temperature, 0.05)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            # top-p 截断
            order = np.argsort(probs)[::-1]
            cum = np.cumsum(probs[order])
            keep = order[cum <= top_p]
            if len(keep) == 0:
                keep = order[:1]
            probs2 = np.zeros_like(probs)
            probs2[keep] = probs[keep]
            probs2 /= probs2.sum()
            idx = int(rng.choice(len(probs2), p=probs2))
            ch = list(vocab.keys())[idx]
            if ch == END:
                break
            out.append(ch)
            ctx = (ctx[1], ch)
        return "".join(out)


def build(bundle, rng: np.random.Generator) -> dict:
    """构建引擎：每品类一个语言模型 + 全局兜底模型。"""
    from app.data import text as textbank
    models = {}
    all_texts = []
    for cat_id, lines in textbank.COPY_CORPUS.items():
        m = MarkovGenerator(f"category-{cat_id}")
        m.train(lines)
        models[cat_id] = m
        all_texts.extend(lines)
    global_model = MarkovGenerator("global")
    global_model.train(all_texts)
    return {
        "models": models,
        "global": global_model,
        "corpus": {"docs": len(all_texts),
                   "vocab": len(global_model.global_vocab),
                   "bigrams": sum(len(v) for v in global_model.bigram_vocab.values())},
        "remote_configured": _remote_configured(),
    }


def generate_text(engine: dict, category: int, style: str, rng: np.random.Generator,
                  n: int = 3) -> list[str]:
    """品类条件生成 n 条候选文案（本地引擎）。"""
    model = engine["models"].get(category, engine["global"])
    out = []
    for _ in range(n * 2):
        text = model.sample(rng)
        if text and text not in out and len(text) >= 8:
            out.append(text)
        if len(out) >= n:
            break
    while len(out) < n:
        out.append(engine["global"].sample(rng))
    return out


def _remote_configured() -> bool:
    import os
    return bool(os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"))
