"""手写 numpy 神经网络：Linear（可无偏置）+ ReLU/SiLU + Adam。

精排模型使用"无偏置 + ReLU + 常数特征"结构：
ReLU 网络对输入是分段线性且（无偏置时）正齐次的，因此
f(x) = Σ_i ∂f/∂x_i · x_i 严格成立，可逐特征精确分解 logit——
这正是信息流"可解释性"面板的数学基础（gradient×input 精确归因）。
Diffusion 去噪器等不需要归因的网络使用带偏置 + SiLU。
"""
import numpy as np


class Linear:
    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator,
                 bias: bool = True):
        self.W = rng.normal(0, np.sqrt(2.0 / (in_dim + out_dim)), size=(in_dim, out_dim))
        self.b = np.zeros(out_dim) if bias else None
        self.bias = bias
        # Adam 状态
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b) if bias else None
        self.vb = np.zeros_like(self.b) if bias else None
        # 反向传播缓存
        self.x = None
        self.gW = None
        self.gb = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        out = x @ self.W
        if self.b is not None:
            out = out + self.b
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.gW = self.x.T @ dout
        self.gb = dout.sum(axis=0) if self.bias else None
        return dout @ self.W.T

    def zero_grad(self):
        self.gW = None
        self.gb = None

    def adam_step(self, lr: float, t: int, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.mW = b1 * self.mW + (1 - b1) * self.gW
        self.vW = b2 * self.vW + (1 - b2) * (self.gW ** 2)
        mh = self.mW / (1 - b1 ** t)
        vh = self.vW / (1 - b2 ** t)
        self.W -= lr * mh / (np.sqrt(vh) + eps)
        if self.bias:
            self.mb = b1 * self.mb + (1 - b1) * self.gb
            self.vb = b2 * self.vb + (1 - b2) * (self.gb ** 2)
            mhb = self.mb / (1 - b1 ** t)
            vhb = self.vb / (1 - b2 ** t)
            self.b -= lr * mhb / (np.sqrt(vhb) + eps)

    def n_params(self) -> int:
        return self.W.size + (self.b.size if self.bias else 0)


def relu(x): return np.maximum(x, 0.0)


def silu(x):
    return x * sigmoid(x)          # 数值安全：sigmoid 内部有 clip


class MLP:
    """简单序列网络：Linear → act → Linear → act → ...（最后一层不接激活，返回 logits）。"""

    def __init__(self, dims: list[int], rng: np.random.Generator, act: str = "relu",
                 bias: bool = True):
        self.layers: list[Linear] = []
        self.acts: list = []
        for i in range(len(dims) - 1):
            self.layers.append(Linear(dims[i], dims[i + 1], rng, bias=bias))
            self.acts.append(relu if act == "relu" else silu if act == "silu" else None)
        self.acts[-1] = None
        self.t = 0
        self._pre_acts: list[np.ndarray] = []

    def forward(self, x: np.ndarray, cache: bool = False):
        pre_acts = []
        for layer, act in zip(self.layers, self.acts):
            x = layer.forward(x)
            if act is not None:
                pre_acts.append(x)
                x = act(x)
        if cache:
            self._pre_acts = pre_acts
        return x

    def backward(self, dout: np.ndarray):
        for layer, act in reversed(list(zip(self.layers, self.acts))):
            if act is not None:
                z = self._pre_acts.pop()
                if act is relu:
                    dout = dout * (z > 0)
                else:  # silu'(z) = σ(z) + z·σ(z)·(1−σ(z))
                    sg = sigmoid(z)
                    dout = dout * (sg + z * sg * (1.0 - sg))
            dout = layer.backward(dout)
        return dout

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def adam_step(self, lr: float):
        self.t += 1
        for layer in self.layers:
            layer.adam_step(lr, self.t)

    def n_params(self) -> int:
        return sum(l.n_params() for l in self.layers)

    def params(self) -> dict:
        return {f"l{i}": {"W": l.W, "b": l.b} for i, l in enumerate(self.layers)}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

