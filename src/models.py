"""1D models from the PTB-XL benchmark: xresnet1d (50/101) and inception1d.

Re-implemented in plain PyTorch after the fastai-based versions in
ecg_ptbxl_benchmarking, with the same default hyper-parameters
(kernel size 5 for xresnet1d, kernel sizes 39/19/9 for inception1d,
concat-pooling head with one 128-unit hidden layer and dropout 0.5).
"""
from __future__ import annotations

import torch
from torch import nn


# ---------------------------------------------------------------- shared head
class AdaptiveConcatPool1d(nn.Module):
    def forward(self, x):
        return torch.cat([x.amax(-1), x.mean(-1)], dim=1)


def make_head(nf: int, n_classes: int, lin_ftrs=(128,), ps: float = 0.5) -> nn.Sequential:
    sizes = [2 * nf, *lin_ftrs, n_classes]
    drops = [ps / 2] * (len(sizes) - 2) + [ps]
    layers: list[nn.Module] = [AdaptiveConcatPool1d()]
    for i, (n_in, n_out, p) in enumerate(zip(sizes[:-1], sizes[1:], drops)):
        layers += [nn.BatchNorm1d(n_in), nn.Dropout(p), nn.Linear(n_in, n_out)]
        if i < len(sizes) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------- xresnet1d
def conv_bn(ni, nf, ks, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, expansion, ni, nh, stride=1, ks=5):
        super().__init__()
        nf, ni = nh * expansion, ni * expansion
        if expansion == 1:
            self.convs = nn.Sequential(conv_bn(ni, nh, ks, stride), conv_bn(nh, nf, ks, act=False, zero_bn=True))
        else:
            self.convs = nn.Sequential(conv_bn(ni, nh, 1), conv_bn(nh, nh, ks, stride),
                                       conv_bn(nh, nf, 1, act=False, zero_bn=True))
        idpath = []
        if stride != 1:
            idpath.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nf:
            idpath.append(conv_bn(ni, nf, 1, act=False))
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Module):
    def __init__(self, expansion, layers, n_classes, c_in=12, ks=5, ks_stem=5,
                 stem_szs=(32, 32, 64), lin_ftrs=(128,), ps=0.5):
        super().__init__()
        stem_szs = [c_in, *stem_szs]
        stem = [conv_bn(stem_szs[i], stem_szs[i + 1], ks_stem, stride=2 if i == 0 else 1) for i in range(3)]
        block_szs = [64 // expansion, 64, 128, 256, 512] + [256] * (len(layers) - 4)
        blocks = []
        for i, n in enumerate(layers):
            ni, nf = block_szs[i], block_szs[i + 1]
            blocks.append(nn.Sequential(*[
                ResBlock(expansion, ni if j == 0 else nf, nf, stride=1 if (i == 0 or j > 0) else 2, ks=ks)
                for j in range(n)]))
        self.body = nn.Sequential(*stem, nn.MaxPool1d(3, stride=2, padding=1), *blocks)
        self.head = make_head(block_szs[-1] * expansion, n_classes, lin_ftrs, ps)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        return self.head(self.body(x))


def xresnet1d50(n_classes, **kw):
    return XResNet1d(4, [3, 4, 6, 3], n_classes, **kw)


def xresnet1d101(n_classes, **kw):
    return XResNet1d(4, [3, 4, 23, 3], n_classes, **kw)


# ---------------------------------------------------------------- inception1d
class InceptionBlock1d(nn.Module):
    def __init__(self, ni, nb_filters=32, kss=(39, 19, 9), bottleneck_size=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(ni, bottleneck_size, 1, bias=False) if bottleneck_size > 0 else nn.Identity()
        nb = bottleneck_size if bottleneck_size > 0 else ni
        self.convs = nn.ModuleList([nn.Conv1d(nb, nb_filters, k, padding=k // 2, bias=False) for k in kss])
        self.conv_bottle = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(ni, nb_filters, 1, bias=False))
        self.bn_relu = nn.Sequential(nn.BatchNorm1d((len(kss) + 1) * nb_filters), nn.ReLU(inplace=True))

    def forward(self, x):
        b = self.bottleneck(x)
        return self.bn_relu(torch.cat([c(b) for c in self.convs] + [self.conv_bottle(x)], dim=1))


class Shortcut1d(nn.Module):
    def __init__(self, ni, nf):
        super().__init__()
        self.conv = nn.Conv1d(ni, nf, 1, bias=False)
        self.bn = nn.BatchNorm1d(nf)
        self.act = nn.ReLU(inplace=True)

    def forward(self, inp, out):
        return self.act(out + self.bn(self.conv(inp)))


class Inception1d(nn.Module):
    def __init__(self, n_classes, c_in=12, kernel_size=40, depth=6, bottleneck_size=32, nb_filters=32,
                 use_residual=True, lin_ftrs=(128,), ps=0.5):
        super().__init__()
        assert kernel_size >= 40
        kss = [k - 1 if k % 2 == 0 else k for k in (kernel_size, kernel_size // 2, kernel_size // 4)]
        n_out = nb_filters * (len(kss) + 1)
        self.blocks = nn.ModuleList([
            InceptionBlock1d(c_in if d == 0 else n_out, nb_filters, kss, bottleneck_size) for d in range(depth)])
        self.use_residual = use_residual
        self.shortcuts = nn.ModuleList([
            Shortcut1d(c_in if d == 0 else n_out, n_out) for d in range(depth // 3)])
        self.head = make_head(n_out, n_classes, lin_ftrs, ps)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        res = x
        for d, block in enumerate(self.blocks):
            x = block(x)
            if self.use_residual and d % 3 == 2:
                x = self.shortcuts[d // 3](res, x)
                res = x
        return self.head(x)


MODELS = {"xresnet1d50": xresnet1d50, "xresnet1d101": xresnet1d101, "inception1d": Inception1d}


def build_model(name: str, n_classes: int, **kw) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    return MODELS[name](n_classes, **kw)
