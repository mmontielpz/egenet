import torch
import torch.nn as nn
from typing import Optional


def build_block(cfg, *args):

    if cfg.MODEL.BACKBONE.BLOCK_NAME.lower() == 'fusedmbconv':
        return FusedMBConv(*args)
    else:
        raise ValueError("This block doesn't exists")


class LinearBlock(nn.Module):
    def __init__(self, in_fts, out_fts):
        super().__init__()
        self.linear = nn.Linear(in_fts, out_fts)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.linear(x))
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_fts, out_fts, ks, s=1,
                 p=0, g=1, b=True, bn=True, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_fts, out_fts, kernel_size=ks,
                              stride=s, padding=p, groups=g, bias=b)
        self.bn = nn.BatchNorm2d(out_fts) if bn else nn.Identity()
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        x = self.act(self.bn(self.conv(x)))
        return x


class ResidualBlock(nn.Module):
    def __init__(self, block: nn.Module,
                 shortcut: Optional[nn.Module] = None):
        super().__init__()
        self.block = block
        self.shortcut = shortcut

    def forward(self, x):
        res = torch.clone(x)
        x = self.block(x)
        if self.shortcut:
            res = self.shortcut(res)
        x += res
        return x


class SEBlock(nn.Module):
    def __init__(self, in_fts, r=4):
        super().__init__()
        self.squeeze = nn.AdaptiveMaxPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(in_fts, in_fts // r, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(in_fts // r, in_fts, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        s = self.squeeze(x)
        e = self.excitation(s)
        return x * e


class FusedMBConv(nn.Module):
    def __init__(self, in_fts, out_fts, s, p, bn, exp=4):
        super().__init__()
        self.in_fts = in_fts
        self.out_fts = out_fts
        self.s = s
        self.exp = exp

        res = ResidualBlock if in_fts == out_fts else nn.Sequential
        exp_fts = in_fts * exp
        self.res = nn.Sequential(
            res(
                nn.Sequential(
                    ConvBlock(in_fts, exp_fts, ks=3, s=s, p=p, bn=bn),
                    SEBlock(exp_fts),
                    ConvBlock(exp_fts, out_fts, ks=1, act=False, bn=bn),
                ),
            )
        )
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.res(x))
        return x

# Tests

# x = torch.randn((1, 3, 224, 224))
# fusedblock = FusedMBConv(3, 6, 2, True, 2)
# print(fusedblock(x).shape)
