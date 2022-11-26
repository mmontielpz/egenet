import pathmagic

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.utils import (
    one_hot_batch, xy2cxcy
)

assert pathmagic


class FocalLoss(nn.Module):
    def __init__(self, num_classes=0, alpha=0.25, gamma=2):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits, target):
        # Make targets to one-hot encoder
        target = one_hot_batch(target.unsqueeze(1), num_classes=self.num_classes).float()
        pred = pred_logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none')

        if self.alpha != 1:
            alpha = target * self.alpha + (1. - target) * (1. - self.alpha)
        else:
            alpha = 1

        pt = torch.where(target == 1,  pred, 1 - pred)

        return torch.mean((alpha * ((1.0 - pt) ** self.gamma) * ce))


class CIoULoss(nn.Module):
    def __init__(self, stuff):
        super().__init__()


    def forward(self, pred_bb, target_bb):
        pass

        # Compute Intersection over Union


### Testing Regression BBox dummy examples
from modules.utils import (
    gen_dummy_bbox, xy2cxcy, cxcy2xy
)

from modules.vis import show_corner_bb
import matplotlib.pyplot as plt

# Create 5 bbounding boxes

num_bboxes = 5
img_size = (3, 320, 320)
min_area = 36

gt_bbs = []
pred_bbs = []

for n_bbox in range(num_bboxes):

    # Random generate gt and pred bbox
    gt_bb = gen_dummy_bbox(img_size, min_area)
    pred_bb = gen_dummy_bbox(img_size, min_area)

    # Add gt and pred bbs
    gt_bbs.append(gt_bb)
    pred_bbs.append(pred_bb)

# Convert nested bbs to torch bbs
gt_bbs = torch.FloatTensor(gt_bbs)
pred_bbs = torch.FloatTensor(pred_bbs)

# Create dummy img
dummy_img = torch.zeros(size=img_size).to(torch.uint8)
dummy_img = torch.permute(dummy_img, (1, 2, 0))
dummy_img = dummy_img.numpy()

# Get first BBox and convert it

# Create Regression loss (Hubber Loss)
hubber_loss = nn.SmoothL1Loss()

# Display bbox
# plt.hold(True)
show_corner_bb(dummy_img, gt_bbs[0], 'green')
show_corner_bb(dummy_img, pred_bbs[0], 'red')
plt.show()


#


# # Testing Focal Loss
# device = ['cuda' if torch.cuda.is_available() else 'cpu'][0]
#
# # Select number of classes
# num_classes = 10
#
# # Generate random targets
# targets = torch.where(torch.rand((num_classes)) < 0.8,
#                       torch.zeros((num_classes)),
#                       torch.ones((num_classes)))
#
# # Generate random probs
# probs = torch.rand(num_classes)
#
# print(f'targets size: {targets.size()}')
# print(f'len of targets: {len(targets)}')
# print(f'targets: {targets}')
#
# print()
#
# print(f'probs size: {probs.size()}')
# print(f'len of probs: {len(probs)}')
# print(f'probs: {probs}')
#
# # ce_loss = nn.CrossEntropyLoss()
# ce_loss = nn.BCEWithLogitsLoss()
# print(f'BCE Loss: {ce_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
#
# focal_loss = FocalLoss(alpha=1, gamma=0)
# print(f'Focal Loss: {focal_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
#
# # Compare Cross-Entropy Loss with Focal Loss
# print("Focal loss with gamma=0 should be the same as cross-entropy.")
#
# # ce_loss = nn.CrossEntropyLoss()
# ce_loss = nn.BCEWithLogitsLoss()
# print(f'BCE Loss: {0.75*ce_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
#
# focal_loss = FocalLoss(alpha=0.25, gamma=0)
# print(f'Focal Loss: {focal_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
#
# ce_loss = nn.BCEWithLogitsLoss()
# print(f'BCE Loss: {ce_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
#
# focal_loss = FocalLoss(alpha=0.25, gamma=2)
# print(f'Focal Loss: {focal_loss(probs.unsqueeze(0), targets.unsqueeze(0))}')
