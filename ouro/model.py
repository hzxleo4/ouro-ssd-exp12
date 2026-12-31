"""Single-device training path matching the previous Ouro selective-offload experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
MODEL_KEY = "OURO_MODEL_DIR"
MODEL = "ByteDance/Ouro-1.4B"
REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
SHA = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
DIMS = (2048, 24, 5632, 49152, 16, 128)
KEYS = (
    "hidden_size",
    "num_hidden_layers",
    "intermediate_size",
    "vocab_size",
    "num_attention_heads",
    "head_dim",
)


def load_config(path):
    cfg = json.loads(path.read_text())
    dims = tuple(cfg[k] for k in KEYS)
    if (
        dims != DIMS
        or cfg["num_key_value_heads"] != 16
        or cfg["attention_dropout"] != 0
        or cfg["tie_word_embeddings"]
        or set(cfg["layer_types"]) != {"full_attention"}
    ):
        raise ValueError(f"Unexpected Ouro config at {path}: {dims}")
    return cfg


def _configured_path(value):
    if not value or not value.strip() or any(c in value for c in "\r\n\0"):
        raise ValueError(f"Set a non-empty {MODEL_KEY} directory in {ENV_FILE}")
    root = ENV_FILE.parent / Path(value).expanduser()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(root)
    return root


def model_dir(directory=None):
    """Resolve the offline override, repository .env, or legacy working-directory default."""
    if directory:
        return Path(directory).expanduser()
    if not ENV_FILE.exists():
        return Path.cwd() / "Ouro-1.4B"
    from dotenv import dotenv_values

    return _configured_path(dotenv_values(ENV_FILE, interpolate=False).get(MODEL_KEY))


def configure_model_dir(value):
    """Update only the model location. Keep unrelated local settings intact."""
    from dotenv import set_key

    _configured_path(value)
    set_key(ENV_FILE, MODEL_KEY, value)


def files(directory=None):
    """Use local weights first. Only an explicit --model-dir forbids downloading missing files."""
    root = model_dir(directory)
    paths = root / "config.json", root / "model.safetensors"
    print(f"Model directory: {root.absolute()}", flush=True)
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return paths
    if directory:
        raise FileNotFoundError("Missing file(s) in --model-dir: " + ", ".join(map(str, missing)))

    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import hf_hub_download

    for path in missing:
        hf_hub_download(MODEL, path.name, revision=REV, local_dir=str(root), token=False)
    return paths


def model_cli():
    parser = argparse.ArgumentParser(description="Show or configure the Ouro model folder.")
    parser.add_argument(
        "--configure", action="store_true", help="prompt for and save OURO_MODEL_DIR in .env"
    )
    parser.add_argument("--download", action="store_true", help="fetch missing files without training")
    args = parser.parse_args()
    try:
        if args.configure:
            value = input("Ouro 模型目录（直接存放 config.json 和 model.safetensors）> ").strip()
            configure_model_dir(value)
            print(f"Saved {MODEL_KEY} in {ENV_FILE}")
        if args.download:
            for path in files():
                print(path)
        else:
            print(f"Model directory: {model_dir()}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


class Norm(nn.Module):
    def __init__(self, h, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(h))
        self.eps = eps

    def forward(self, x):
        v = x.float()
        v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * v.to(x.dtype)


def rope(x, dim, theta):
    idx = torch.arange(0, dim, 2, dtype=torch.float32, device=x.device)
    freq = 1.0 / (theta ** (idx / dim))
    pos = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)
    phase = torch.outer(pos, freq).repeat(1, 2)[None, None, :, :]
    return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, ff = c["hidden_size"], c["intermediate_size"]
        self.n, self.d = c["num_attention_heads"], c["head_dim"]
        self.self_attn = nn.Module()
        for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, key, nn.Linear(h, h, bias=False))
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(h, ff, bias=False)
        self.mlp.up_proj = nn.Linear(h, ff, bias=False)
        self.mlp.down_proj = nn.Linear(ff, h, bias=False)
        for name in (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
        ):
            setattr(self, name, Norm(h, c["rms_norm_eps"]))

    def attention(self, u, cos, sin, watch=None):
        b, s, h = u.shape
        a = self.self_attn
        if watch:
            watch.tag("qkv")
        q, k, v = (
            proj(u).view(b, s, self.n, self.d).transpose(1, 2)
            for proj in (a.q_proj, a.k_proj, a.v_proj)
        )
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if watch:
            watch.tag("sdpa")
        y = F.scaled_dot_product_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), is_causal=True, dropout_p=0.0
        )
        if watch:
            watch.tag("out_proj")
        return a.o_proj(y.transpose(1, 2).contiguous().view(b, s, h))

    def feed_forward(self, u, watch=None):
        m = self.mlp
        if watch:
            watch.tag("gate_up")
        gate, up = m.gate_proj(u), m.up_proj(u)
        if watch:
            watch.tag("swiglu")
        z = F.silu(gate) * up
        if watch:
            watch.tag("down")
        return m.down_proj(z)

    def forward(self, x, cos, sin, policy="none", watch=None):
        def norm(module, t, label):
            if watch:
                watch.tag(label)
            return remat(module, t) if policy == "norm" else module(t)

        u = norm(self.input_layernorm, x, "norm1")
        if policy == "attention":
            if watch:
                watch.tag("attn_input")
            y = remat(self.attention, u, cos, sin)
        else:
            y = self.attention(u, cos, sin, watch)
        x = x + norm(self.input_layernorm_2, y, "norm2")
        u = norm(self.post_attention_layernorm, x, "norm3")
        if policy == "mlp":
            if watch:
                watch.tag("mlp_input")
            z = remat(self.feed_forward, u)
        else:
            z = self.feed_forward(u, watch)
        return x + norm(self.post_attention_layernorm_2, z, "norm4")


POLICIES = ("none", "norm", "attention", "mlp", "tail", "layer")


def remat(fn, *args):
    # The pinned Ouro configuration has dropout disabled.
    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


class Ouro(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        h, v = c["hidden_size"], c["vocab_size"]
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(v, h)
        self.model.layers = nn.ModuleList(Block(c) for _ in range(c["num_hidden_layers"]))
        self.model.norm = Norm(h, c["rms_norm_eps"])
        self.model.early_exit_gate = nn.Linear(h, 1)
        self.lm_head = nn.Linear(h, v, bias=False)

    def forward(self, ids, loops, trace=None, head="original", *, policy="layer", watch=None):
        """The original Exp 1 path remains per-layer checkpointing by default."""
        if policy not in POLICIES or (trace and policy != "layer"):
            raise ValueError("The legacy input trace requires layer checkpointing")
        if watch:
            watch.tag("embedding")
        x = self.model.embed_tokens(ids)
        cos, sin = rope(x, self.cfg["head_dim"], self.cfg["rope_theta"])
        if watch:
            watch.constants(cos, sin)
        states, gates = [], []
        depth = len(self.model.layers)
        for r in range(1, loops + 1):
            for j, block in enumerate(self.model.layers, 1):
                idx = (r - 1) * depth + j
                if trace:
                    trace.begin(x, r, j)
                if watch:
                    watch.enter(idx)
                if policy == "layer":
                    x = remat(block, x, cos, sin)
                else:
                    x = block(x, cos, sin, policy, watch)
                if trace:
                    trace.end()
                if watch:
                    watch.output(x, idx)
            if watch:
                watch.tag("exit_norm")
            x = remat(self.model.norm, x) if policy == "norm" else self.model.norm(x)
            states.append(x)
            if watch:
                watch.tag("exit_gate")
            gates.append(self.model.early_exit_gate(x))
        if trace:
            trace.mark("backbone_end")
        if watch:
            watch.enter(depth * loops + 1)
            watch.tag("tail_input" if policy == "tail" else "mix")
        if policy == "tail":

            def tail(*xs):
                return self.readout(ids, xs[:loops], xs[loops:], head)

            return remat(tail, *states, *gates)
        return self.readout(ids, states, gates, head, trace, watch)

    def readout(self, ids, states, gates, head, trace=None, watch=None):
        remain, prob = torch.ones_like(gates[0]), []
        for g in gates[:-1]:
            p = g.sigmoid()
            prob.append(p * remain)
            remain = remain * (1.0 - p)
        probs = torch.cat(prob + [remain], dim=-1)
        if watch:
            watch.tag("head")
        total = None
        for i, h in enumerate(states):
            piece = self.lm_head(h) if head == "original" else h
            w = probs[..., i : i + 1]
            total = piece * w if total is None else total + piece * w
        logits = self.lm_head(total) if head == "merged" else total
        if trace:
            trace.mark("projection_end")
        if watch:
            watch.tag("loss")
        labels = F.pad(ids, (0, 1), value=-100)[:, 1:].contiguous()
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.flatten())


def build(directory, toy, device):
    if toy:
        c = dict(zip(KEYS, (64, 6, 128, 256, 4, 16)))
        c.update(rms_norm_eps=1e-5, rope_theta=10000.0)
        return Ouro(c).to(device).train()
    config, weights = files(directory)
    c = load_config(config)
    if digest(weights) != SHA:
        raise ValueError("model.safetensors SHA-256 mismatch. Use the specified revision " + REV)
    from safetensors.torch import load_file

    with torch.device("meta"):
        net = Ouro(c)
    state = load_file(str(weights), device="cpu")
    if len(state) != 269 or any(w.dtype != torch.bfloat16 for w in state.values()):
        raise ValueError("Expected 269 BF16 parameters from the pinned release")
    net.load_state_dict(state, strict=True, assign=True)
    if sum(p.numel() for p in net.parameters()) != 1_434_652_673:
        raise ValueError("Ouro checkpoint parameter count mismatch")
    return net.to(device).train()


class Trainer:
    """All optimizer states remain on-device. Convert gradients incrementally."""

    def __init__(self, model, gpu):
        self.model = model
        self.params = list(model.parameters())
        self.masters = [
            p.detach().to(dtype=torch.float32, copy=True).requires_grad_() for p in self.params
        ]
        self.opt = torch.optim.AdamW(
            self.masters, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.1, fused=gpu
        )

    def clear(self):
        self.model.zero_grad(set_to_none=True)
        self.opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def update(self):
        for p, m in zip(self.params, self.masters):
            if p.grad is not None:
                m.grad = p.grad.float()
                p.grad = None
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        for p, m in zip(self.params, self.masters):
            p.copy_(m)

    def sample(self):
        return (
            torch.cat([p.grad.flatten()[::4096].float() for p in self.params if p.grad is not None])
            .detach()
            .cpu()
        )


if __name__ == "__main__":
    model_cli()
