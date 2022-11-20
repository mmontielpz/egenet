import pathmagic

import torch
import torch.nn as nn

assert pathmagic


class FocalLoss(nn.modules.loss._WeightedLoss):
    def __init__(self, num_classes=None,
                 class_weight=0.25, gamma=2, device='cpu'):
        super().__init__()

        # Focusing hyper-parameter gamma
        self.gamma = gamma

        # Class weights will act as the alpha parameter
        if num_classes:
            self.weight = torch.FloatTensor([class_weight for i in range(num_classes)])
        else:
            self.weight = None

        self.device = device

        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, input, target):
        focal_loss = 0.0

        # For each class sample calculate focal loss
        for i in range(len(input)):

            # -log(pt)
            cur_ce_loss = self.ce_loss(input[i].view(-1, input[i].size()[-1]),
                                       target[i].view(-1))
            # pt
            pt = torch.exp(-cur_ce_loss)

            if self.weight is not None:
                # alpha * (1-pt)^gamma * (-log(pt))
                cur_focal_loss = self.weight[target[i]] * ((1 - pt) ** self.gamma) * cur_ce_loss
            else:
                # (1-pt)^gamma * -log(pt)
                cur_focal_loss = ((1 - pt) ** self.gamma) * cur_ce_loss

            # Accumulate focal los of each class sample
            focal_loss = focal_loss + cur_focal_loss

        if self.weight is not None:
            focal_loss = focal_loss / self.weight.sum()
            return focal_loss.to(self.device)

        focal_loss = focal_loss / torch.tensor(len(target))
        return focal_loss.to(self.device)


# Testing Focal Loss
device = ['cuda' if torch.cuda.is_available() else 'cpu'][0]

# Num of classes
num_classes = 3

# weight = torch.FloatTensor([0.25, 0.25, 0.25])
weight = torch.FloatTensor([1, 200, 1e-5])

probs = torch.tensor([[0.0, 0.2, 0.8],
                      [0.0, 0.2, 0.5],
                      [0.8, 0.5, 0.1],
                      [0.2, 0.5, 0.3]])

labels = torch.tensor([2, 2, 0, 1])

print(f'probs size: {probs.size()}')
print(f'labels size: {labels.size()}')

print(f'len of probs: {len(probs)}')
print(f'len of labels: {len(labels)}')

#
# focal_loss = FocalLoss(num_classes=3, gamma=2, device=device)
# print("Focal Loss: {}\n".format(focal_loss(probs, labels)))
#
#
# """Focal loss with gamma=0 should be the same as cross-entropy."""
# print("Focal loss with gamma=0 and no weight should be the same as cross-entropy.")
# ce_loss = nn.CrossEntropyLoss()
# print("Cross-Entropy Loss: {}".format(ce_loss(probs, labels)))
#
# focal_loss = FocalLoss(num_classes=None, gamma=0)
# print("Focal Loss(gamma=0, no weight): {}\n".format(focal_loss(probs, labels)))
#
#
# """Focal loss with gamma=0 & weight should be the same as weighted cross-entropy."""
# print("Focal loss with gamma=0 and weight should be the same as cross-entropy.")
# wce_loss = nn.CrossEntropyLoss(weight=weight)
# print("Weighted Cross-Entropy Loss: {}".format(wce_loss(probs, labels)))
#
# focal_loss = FocalLoss(num_classes=3, gamma=0)
# print("Focal Loss(gamma=0): {}".format(focal_loss(probs, labels)))
