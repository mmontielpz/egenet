import torch
import torch.nn as nn


def build_block(cfg, *args):

    if cfg.MODEL.BACKBONE.BLOCK_NAME.lower() == 'fusedmbconv':
        # return FusedMBConv(*args)
        pass
    else:
        raise ValueError(f"{cfg.MODEL.BLOCK_NAME.lower()} doesn't exists")


class EffConv(nn.Module):
    def __init__(self, in_fts, out_fts):
        super().__init__()

        self.dd1w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(1, 3), stride=(1, 1),
                                 padding=(0, 0), bias=False, dilation=(1, 0))

        self.dd1wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(3, 1), stride=(1, 1),
                                 padding=(0, 0), bias=False, dilation=(0, 1))

        self.dd2w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(1, 5), stride=(1, 1),
                                 padding=(1, 3), bias=False, dilation=(0, 2))

        self.dd2wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(5, 1), stride=(1, 1),
                                 padding=(3, 1), bias=False, dilation=(2, 0))

        self.dd3wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(1, 7), stride=(1, 1),
                                 padding=(1, 8), bias=False, dilation=(0, 3))

        self.dd3w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                 kernel_size=(7, 1), stride=(1, 1),
                                 padding=(8, 1), bias=False, dilation=(3, 0))

        self.pw = nn.Conv2d(in_fts*2, out_fts, 1, 1, 0, bias=False)

    def forward(self, x):

        # DDConv1
        lvl1 = self.dd1w1xN(x)
        lvl1 = self.dd1wNx1(lvl1)

        # DDConv2
        lvl2 = self.dd2w1xN(x)
        lvl2 = self.dd2wNx1(lvl2)

        # DDConv3
        lvl3 = self.dd3w1xN(x)
        lvl3 = self.dd3wNx1(lvl3)

        # Addition of previous operations levels (dd1 and dd2)
        res_lvl1x2 = lvl1 + lvl2

        # Addition of previous operation levels
        res_lvl1x2x3 = lvl3 + res_lvl1x2

        # Concatenate all levels (dim=0/1)
        x = torch.cat([res_lvl1x2, res_lvl1x2x3], dim=1)

        # Group Pointwise
        x = self.pw(x)

        return x







# Tests
x = torch.randn((1, 3, 224, 224))
x = x.to("cuda")
effconv = EffConv(3, 6)
effconv = effconv.to("cuda")
print(effconv(x).shape)
