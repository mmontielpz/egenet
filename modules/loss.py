import pathmagic

import torch
import torch.nn as nn
import torch.nn.functional as F

assert pathmagic


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits, target):
        pred = pred_logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none')

        if self.alpha != 1:
            alpha = target * self.alpha + (1. - target) * (1. - self.alpha)
        else:
            alpha = 1

        pt = torch.where(target == 1,  pred, 1 - pred)

        return torch.mean((alpha * ((1.0 - pt) ** self.gamma) * ce))
