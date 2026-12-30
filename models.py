"""CIFAR-10 models and the temporary-mask damage mechanism.

A "damage site" is a module whose output units can be zeroed by a forward hook:
  * CNN / ResNet-18: output channels of a convolution (hooked after its BatchNorm).
  * ViT: hidden neurons of each block's MLP (hooked after GELU).
Sites are grouped into "layers" (conv layer / residual block / encoder block)
for the layer-sensitivity experiment. Hooks never modify parameters.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Site:
    name: str
    group: str          # layer/block this site belongs to
    module: nn.Module   # module whose output is masked
    size: int           # number of maskable units
    dim: int            # unit dimension of the output tensor
    act: object = None  # nonlinearity applied before measuring activation magnitude


def conv_bn(cin, cout, stride=1, k=3):
    return nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout)


class SimpleCNN(nn.Module):
    """Plain VGG-style network: 6 conv-BN-ReLU layers, no skip connections."""

    def __init__(self, widths=(96, 96, 192, 192, 384, 384), n_classes=10):
        super().__init__()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        cin = 3
        for w in widths:
            conv, bn = conv_bn(cin, w)
            self.convs.append(conv)
            self.bns.append(bn)
            cin = w
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = F.relu(bn(conv(x)))
            if i in (1, 3):
                x = F.max_pool2d(x, 2)
            elif i == 5:
                x = F.adaptive_avg_pool2d(x, 1)
        return self.head(x.flatten(1))

    def sites(self):
        return [Site(f"conv{i+1}", f"conv{i+1}", bn, bn.num_features, 1, F.relu)
                for i, bn in enumerate(self.bns)]


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1, self.bn1 = conv_bn(cin, cout, stride)
        self.conv2, self.bn2 = conv_bn(cout, cout)
        self.shortcut = (nn.Sequential(*conv_bn(cin, cout, stride, k=1))
                         if stride != 1 or cin != cout else nn.Identity())
        self.out = nn.Identity()  # hook point for post-addition ("stream") masking

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return self.out(F.relu(self.bn2(self.conv2(y)) + self.shortcut(x)))


class ResNet18(nn.Module):
    """ResNet-18 with a 3x3 stride-1 stem and no initial max-pool."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.conv, self.bn = conv_bn(3, 64)
        blocks, cin = [], 64
        for w, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            blocks += [BasicBlock(cin, w, stride), BasicBlock(w, w, 1)]
            cin = w
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(512, n_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        for b in self.blocks:
            x = b(x)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))

    def sites(self):
        s = [Site("stem", "stem", self.bn, 64, 1, F.relu)]
        for i, b in enumerate(self.blocks):
            g = f"block{i+1}"
            s.append(Site(f"{g}.conv1", g, b.bn1, b.bn1.num_features, 1, F.relu))
            s.append(Site(f"{g}.conv2", g, b.bn2, b.bn2.num_features, 1, None))
        return s

    def stream_sites(self):
        """Secondary experiment: mask the residual stream after each addition."""
        return [Site(f"block{i+1}.out", f"block{i+1}", b.out, b.bn2.num_features, 1)
                for i, b in enumerate(self.blocks)]


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.head_out = nn.Identity()  # hook point: (B, N, heads, head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        return self.proj(self.head_out(x).reshape(B, N, C))


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1, self.gelu, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(self.gelu(self.fc1(self.norm2(x))))


class SmallViT(nn.Module):
    def __init__(self, dim=192, depth=9, heads=6, hidden=576, patch=4, n_classes=10):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, patch)
        n = (32 // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, hidden) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x[:, 0]))

    def sites(self):
        return [Site(f"block{i+1}.mlp", f"block{i+1}", b.gelu, b.fc1.out_features, -1)
                for i, b in enumerate(self.blocks)]

    def head_sites(self):
        """Secondary experiment: mask whole attention heads."""
        return [Site(f"block{i+1}.attn", f"block{i+1}", b.attn.head_out, b.attn.heads, 2)
                for i, b in enumerate(self.blocks)]


MODELS = {"cnn": SimpleCNN, "resnet18": ResNet18, "vit": SmallViT}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- damage

def unit_orders(sites, strategy, seed=0, stats=None):
    """Per-site removal order. Removing a prefix of it gives nested masks."""
    orders = {}
    for i, s in enumerate(sites):
        if strategy == "random":
            orders[s.name] = np.random.default_rng([seed, i]).permutation(s.size)
        else:
            sign = -1 if strategy == "high" else 1
            orders[s.name] = np.argsort(sign * stats[s.name], kind="stable")
    return orders


def make_masks(sites, orders, frac, device):
    """Remove round(frac * size) units independently in every site."""
    masks = {}
    for s in sites:
        m = torch.ones(s.size, device=device)
        k = int(round(frac * s.size))
        m[torch.as_tensor(orders[s.name][:k].copy(), device=device)] = 0
        masks[s.name] = m
    return masks


@contextmanager
def damaged(sites, masks):
    """Temporarily zero the masked units; hooks are removed on exit."""
    handles = []
    for s in sites:
        if s.name not in masks:
            continue

        def hook(_mod, _inp, out, mask=masks[s.name], dim=s.dim):
            shape = [1] * out.ndim
            shape[dim] = -1
            return out * mask.view(shape).to(out.dtype)

        handles.append(s.module.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def activation_stats(model, sites, x, batch=500):
    """Mean absolute activation per unit over calibration inputs."""
    total = {s.name: torch.zeros(s.size, device=x.device) for s in sites}
    handles = []
    for s in sites:
        def hook(_mod, _inp, out, s=s):
            a = out if s.act is None else s.act(out)
            a = a.abs().movedim(s.dim, -1).reshape(-1, s.size)
            total[s.name] += a.mean(0) * len(out)

        handles.append(s.module.register_forward_hook(hook))
    model.eval()
    for i in range(0, len(x), batch):
        model(x[i:i + batch])
    for h in handles:
        h.remove()
    return {k: (v / len(x)).cpu().numpy() for k, v in total.items()}
