import torch
import torch.nn as nn


def build_block(cfg, *args):

    if cfg.MODEL.BLOCK_NAME.lower() == 'lwt':
        return LWTBlock(*args)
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

        self.pw = nn.Conv2d(in_fts, out_fts, 1, 1, 0, bias=False)

    def forward(self, x):

        # DDConv1
        x = self.dd1w1xN(x)
        x = self.dd1wNx1(x)

        # DDConv2
        x = self.dd2w1xN(x)
        x = self.dd2wNx1(x)

        # DDConv3
        x = self.dd3w1xN(x)
        x = self.dd3wNx1(x)

        # Group Pointwise
        x = self.pw(x)

        return x


class REUFunction(torch.autograd.Function):
    """The Rectified Exponential Unit (REU) activation function.
        REU(x) = max(0, x) + min(0, x*e^(x)
        Function
        if x > 0 --> x
        if x <= 0 --> x * e^(x)
        Gradient
        if x >= 0 --> 1
        if x < 0 --> e^(x) * (x + 1)
    """

    @staticmethod
    def forward(ctx, data: torch.Tensor) -> torch.Tensor:
        """Performs a forward pass."""

        # data = data.double()
        ctx.save_for_backward(data)
        return torch.where(data <= 0.0, data * torch.exp(data), data)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """Performs a backpropagation."""

        (data, ) = ctx.saved_tensors
        data = data.double()
        grad = torch.where(data >= 0.0, 1.0, torch.exp(data) * (data + 1))
        return grad_output * grad


class REU(nn.Module):

    def forward(self, x):
        return REUFunction.apply(x)


class LWTBlock(nn.Module):
    def __init__(self, fmap_size, in_fts, out_fts, stride, exp_ratio):
        super().__init__()

        # Expand Features
        exp_fts = in_fts * exp_ratio

        # Create list of block operations
        self.ops = nn.ModuleList()

        # Validate feature map can apply efficient convolution
        if fmap_size > 7:

            self.ops += [
                # Pointwise-linear (Downsampling)
                nn.Conv2d(in_fts, exp_fts, 1, stride, 0, bias=False),
                # Efficient Convolution
                EffConv(exp_fts, out_fts),
                nn.BatchNorm2d(out_fts),
                nn.LeakyReLU()
            ]
        else:

            self.ops += [
                # Depthwise (Downsampling or not)
                nn.Conv2d(in_fts, exp_fts, kernel_size=3,
                          stride=stride, padding=1, bias=False),
                # Pointwise
                # nn.Conv2d(exp_fts, out_fts, kernel_size=1),
                # nn.Conv2d(exp_fts, out_fts, 1, 1, 0, bias=False),
                nn.Conv2d(exp_fts, out_fts, kernel_size=1),
                nn.BatchNorm2d(out_fts),
                nn.LeakyReLU()
                    ]

    def forward(self, x):

        for op in self.ops:
            x = op(x)

        return x


# Tests

# Testing Efficient Convolution Operation
# x = torch.randn((1, 3, 224, 224))
# x = x.to("cuda")
# effconv = EffConv(3, 6)
# effconv = effconv.to("cuda")
# print(effconv(x).shape)


# Testing Light Weight Block
# x = torch.rand((1, 3, 224, 224))
# x = x.to("cuda")
# lwtblock = LWTBlock(224, 3, 6, 2, 2)
# lwtblock = lwtblock.to("cuda")
# print(lwtblock(x))
# print(lwtblock(x).shape)
