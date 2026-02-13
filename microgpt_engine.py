import math
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


class Value:
    __slots__ = ("data", "grad", "_children", "_local_grads")

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data ** (other - 1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def relu(self):
        return Value(max(0.0, self.data), (self,), (float(self.data > 0.0),))

    def __neg__(self):
        return self * -1.0

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def backward(self):
        topo = []
        visited = set()

        def build(v):
            if v in visited:
                return
            visited.add(v)
            for child in v._children:
                build(child)
            topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


def _linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def _softmax_vals(logits):
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _softmax_floats(logits):
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def _matrix(nout, nin, std=0.08):
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


def _to_float_matrix(m):
    return [[v.data for v in row] for row in m]


def _gpt_train(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim):
    tok_emb = state_dict["wte"][token_id]
    pos_emb = state_dict["wpe"][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = _rmsnorm(x)

    for li in range(n_layer):
        x_residual = x
        x = _rmsnorm(x)
        q = _linear(x, state_dict[f"layer{li}.attn_wq"])
        k = _linear(x, state_dict[f"layer{li}.attn_wk"])
        v = _linear(x, state_dict[f"layer{li}.attn_wv"])
        keys[li].append(k)
        values[li].append(v)

        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs : hs + head_dim]
            k_h = [ki[hs : hs + head_dim] for ki in keys[li]]
            v_h = [vi[hs : hs + head_dim] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / (head_dim**0.5)
                for t in range(len(k_h))
            ]
            attn_weights = _softmax_vals(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)

        x = _linear(x_attn, state_dict[f"layer{li}.attn_wo"])
        x = [a + b for a, b in zip(x, x_residual)]

        x_residual = x
        x = _rmsnorm(x)
        x = _linear(x, state_dict[f"layer{li}.mlp_fc1"])
        x = [xi.relu() for xi in x]
        x = _linear(x, state_dict[f"layer{li}.mlp_fc2"])
        x = [a + b for a, b in zip(x, x_residual)]

    return _linear(x, state_dict["lm_head"])


def _gpt_infer(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim):
    tok_emb = state_dict["wte"][token_id]
    pos_emb = state_dict["wpe"][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]

    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    x = [xi * scale for xi in x]

    for li in range(n_layer):
        x_residual = x
        ms = sum(xi * xi for xi in x) / len(x)
        scale = (ms + 1e-5) ** -0.5
        x = [xi * scale for xi in x]

        def lin(vec, mat):
            out = []
            for row in mat:
                out.append(sum(w * v for w, v in zip(row, vec)))
            return out

        q = lin(x, state_dict[f"layer{li}.attn_wq"])
        k = lin(x, state_dict[f"layer{li}.attn_wk"])
        v = lin(x, state_dict[f"layer{li}.attn_wv"])
        keys[li].append(k)
        values[li].append(v)

        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs : hs + head_dim]
            k_h = [ki[hs : hs + head_dim] for ki in keys[li]]
            v_h = [vi[hs : hs + head_dim] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / (head_dim**0.5)
                for t in range(len(k_h))
            ]
            attn_weights = _softmax_floats(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)

        x = lin(x_attn, state_dict[f"layer{li}.attn_wo"])
        x = [a + b for a, b in zip(x, x_residual)]

        x_residual = x
        ms = sum(xi * xi for xi in x) / len(x)
        scale = (ms + 1e-5) ** -0.5
        x = [xi * scale for xi in x]

        x = lin(x, state_dict[f"layer{li}.mlp_fc1"])
        x = [max(0.0, xi) for xi in x]
        x = lin(x, state_dict[f"layer{li}.mlp_fc2"])
        x = [a + b for a, b in zip(x, x_residual)]

    logits = []
    for row in state_dict["lm_head"]:
        logits.append(sum(w * v for w, v in zip(row, x)))
    return logits


@dataclass
class TrainConfig:
    n_embd: int = 16
    n_head: int = 4
    n_layer: int = 1
    block_size: int = 16
    num_steps: int = 400
    learning_rate: float = 0.01
    beta1: float = 0.85
    beta2: float = 0.99
    eps_adam: float = 1e-8
    seed: int = 42


def train_model(
    dataset_path: Path,
    output_path: Path,
    config: TrainConfig,
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> dict:
    random.seed(config.seed)
    docs = [l.strip() for l in dataset_path.read_text().splitlines() if l.strip()]
    if not docs:
        raise ValueError("Training file is empty after stripping blank lines.")
    random.shuffle(docs)

    uchars = sorted(set("".join(docs)))
    bos = len(uchars)
    vocab_size = len(uchars) + 1

    if config.n_embd % config.n_head != 0:
        raise ValueError("n_embd must be divisible by n_head")
    head_dim = config.n_embd // config.n_head

    state_dict = {
        "wte": _matrix(vocab_size, config.n_embd),
        "wpe": _matrix(config.block_size, config.n_embd),
        "lm_head": _matrix(vocab_size, config.n_embd),
    }

    for i in range(config.n_layer):
        state_dict[f"layer{i}.attn_wq"] = _matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wk"] = _matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wv"] = _matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.attn_wo"] = _matrix(config.n_embd, config.n_embd)
        state_dict[f"layer{i}.mlp_fc1"] = _matrix(4 * config.n_embd, config.n_embd)
        state_dict[f"layer{i}.mlp_fc2"] = _matrix(config.n_embd, 4 * config.n_embd)

    params = [p for mat in state_dict.values() for row in mat for p in row]
    m = [0.0] * len(params)
    v = [0.0] * len(params)
    losses = []
    started_at = time.time()

    stopped_early = False
    for step in range(config.num_steps):
        doc = docs[step % len(docs)]
        token_ids = [bos] + [uchars.index(ch) for ch in doc] + [bos]
        n = min(config.block_size, len(token_ids) - 1)

        keys = [[] for _ in range(config.n_layer)]
        values = [[] for _ in range(config.n_layer)]

        step_losses = []
        for pos_id in range(n):
            token_id = token_ids[pos_id]
            target_id = token_ids[pos_id + 1]
            logits = _gpt_train(
                token_id,
                pos_id,
                keys,
                values,
                state_dict,
                config.n_layer,
                config.n_head,
                head_dim,
            )
            probs = _softmax_vals(logits)
            step_losses.append(-probs[target_id].log())

        loss = (1.0 / n) * sum(step_losses)
        loss.backward()
        losses.append(loss.data)

        lr_t = config.learning_rate * (1 - step / config.num_steps)
        for i, p in enumerate(params):
            m[i] = config.beta1 * m[i] + (1 - config.beta1) * p.grad
            v[i] = config.beta2 * v[i] + (1 - config.beta2) * (p.grad**2)
            m_hat = m[i] / (1 - config.beta1 ** (step + 1))
            v_hat = v[i] / (1 - config.beta2 ** (step + 1))
            p.data -= lr_t * m_hat / ((v_hat**0.5) + config.eps_adam)
            p.grad = 0.0

        if progress_cb is not None:
            progress_cb(step + 1, config.num_steps, loss.data, time.time() - started_at)

        if stop_check is not None and stop_check():
            stopped_early = True
            break

    payload = {
        "uchars": uchars,
        "bos": bos,
        "config": {
            "n_embd": config.n_embd,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "block_size": config.block_size,
        },
        "state_dict": {k: _to_float_matrix(vv) for k, vv in state_dict.items()},
        "metadata": {
            "dataset": dataset_path.name,
            "num_docs": len(docs),
            "steps_requested": config.num_steps,
            "steps_completed": len(losses),
            "stopped_early": stopped_early,
            "avg_loss": sum(losses) / len(losses),
            "final_loss": losses[-1],
            "duration_sec": time.time() - started_at,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(payload, f)

    return payload["metadata"]


def load_model(model_path: Path):
    with model_path.open("rb") as f:
        return pickle.load(f)


def generate_samples(model_path: Path, sample_count: int, temperature: float):
    if sample_count < 1:
        raise ValueError("sample_count must be >= 1")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    payload = load_model(model_path)
    uchars = payload["uchars"]
    bos = payload["bos"]
    cfg = payload["config"]
    state_dict = payload["state_dict"]

    n_layer = cfg["n_layer"]
    n_head = cfg["n_head"]
    head_dim = cfg["n_embd"] // cfg["n_head"]
    block_size = cfg["block_size"]
    vocab_size = len(uchars) + 1

    samples = []
    for _ in range(sample_count):
        keys = [[] for _ in range(n_layer)]
        values = [[] for _ in range(n_layer)]
        token_id = bos
        out_chars = []

        for pos_id in range(block_size):
            logits = _gpt_infer(token_id, pos_id, keys, values, state_dict, n_layer, n_head, head_dim)
            scaled = [l / temperature for l in logits]
            probs = _softmax_floats(scaled)
            token_id = random.choices(range(vocab_size), weights=probs)[0]
            if token_id == bos:
                break
            out_chars.append(uchars[token_id])

        samples.append("".join(out_chars))

    return samples
