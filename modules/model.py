import pathmagic

import torch.nn as nn

from modules.backbone import build_backbone
from modules.detector import build_detector

assert pathmagic


class RetDet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.backbone = build_backbone(cfg)
        self.detector = build_detector(cfg)

    def forward(self, x):

        # Return backbone feature maps
        fts = self.backbone(x)

        if self.cfg.MODEL.DETECTOR.MODE:
            # Return classification (backbone mode)
            return fts

        else:
            # Return detection
            cls_pred, bbox_pred = self.detector(fts)
            return cls_pred, bbox_pred





# class BB_model(nn.Module):
#     def __init__(self):
#         super(BB_model, self).__init__()
#         resnet = models.resnet34(pretrained=True)
#         layers = list(resnet.children())[:8]
#         self.features1 = nn.Sequential(*layers[:6])
#         self.features2 = nn.Sequential(*layers[6:])
#         self.classifier = nn.Sequential(nn.BatchNorm1d(512), nn.Linear(512, 4))
#         self.bb = nn.Sequential(nn.BatchNorm1d(512), nn.Linear(512, 4))
#
#     def forward(self, x):
#         x = self.features1(x)
#         x = self.features2(x)
#         x = F.relu(x)
#         x = nn.AdaptiveAvgPool2d((1,1))(x)
#         x = x.view(x.shape[0], -1)
#         return self.classifier(x), self.bb(x)
