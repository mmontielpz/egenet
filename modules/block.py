# import torch
import torch.nn as nn


class ADDSBC(nn.Module):
    def __init__(self, in_fts, out_fts):
        super(ADDSBC, self).__init__()

        self.name = "addsbc"

        self.addsbc1w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(1, 3), stride=(1, 1),
                                     padding=(0, 0), bias=False,
                                     dilation=(1, 0))

        self.addsbc1wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(3, 1), stride=(1, 1),
                                     padding=(0, 0), bias=False,
                                     dilation=(0, 1))

        self.addsbc2w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(1, 5), stride=(1, 1),
                                     padding=(0, 4), bias=False,
                                     dilation=(0, 2))

        self.addsbc2wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(5, 1), stride=(1, 1),
                                     padding=(4, 0), bias=False,
                                     dilation=(2, 0))

        self.addsbc3w1xN = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(1, 7), stride=(1, 1),
                                     padding=(0, 9), bias=False,
                                     dilation=(0, 3))

        self.addsbc3wNx1 = nn.Conv2d(in_fts, 1 * in_fts, groups=in_fts,
                                     kernel_size=(7, 1), stride=(1, 1),
                                     padding=(9, 0), bias=False,
                                     dilation=(3, 0))

        self.pw = nn.Conv2d(in_fts, out_fts, 1, 1, 0, bias=False)

    def forward(self, x):

        # kernel size (3x3) dilation rate 1
        x = self.addsbc1w1xN(x)
        x = self.addsbc1wNx1(x)

        # kernel size (5x5) dilation rate 2
        x = self.addsbc2w1xN(x)
        x = self.addsbc2wNx1(x)

        # kernel size (7x7) dilation rate 3
        x = self.addsbc3w1xN(x)
        x = self.addsbc3wNx1(x)

        # Group Pointwise
        x = self.pw(x)

        return x


class EGEBlock(nn.Module):
    def __init__(self, fmap_size, in_fts, out_fts, stride, exp_ratio):
        super(EGEBlock, self).__init__()

        self.name = "egeblock"

        # Expand Features
        exp_fts = in_fts * exp_ratio

        # Create list of block operations
        self.ops = list()

        # Validate feature map can apply efficient convolution
        if fmap_size > 7:

            self.ops += [
                # Pointwise-linear (Downsampling)
                nn.Conv2d(in_fts, exp_fts, 1, stride, 0, bias=False),
                # Efficient Convolution
                # Asymmetric Dilated Depth Separable Bottle Neck Convolution
                ADDSBC(exp_fts, out_fts),
                nn.BatchNorm2d(out_fts),
                nn.LeakyReLU()
            ]
        else:

            self.ops += [
                # Depthwise (Downsampling or not)
                nn.Conv2d(in_fts, exp_fts, kernel_size=3,
                          stride=stride, padding=1, bias=False),
                # Pointwise
                nn.Conv2d(exp_fts, out_fts, kernel_size=1),
                nn.BatchNorm2d(out_fts),
                nn.LeakyReLU()
                    ]

        self.ops = nn.ModuleList(self.ops)

    def forward(self, x):

        for op in self.ops:
            x = op(x)

        return x
