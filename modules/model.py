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

        if self.cfg.MODEL.BACKBONE_MODE:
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



### Test Model ###

# import torch
# from config import cfg
#
# # Set detector mode
# cfg.MODEL.DETECTOR_MODE = True
#
# # Build model
# model = RetDet(cfg)
#
# # Send model to device
# model = model.to("cuda")
#
# # Creating dummy data
# dummy_x = torch.rand(size=(16, 3, cfg.DATASET.IMAGE_SIZE, cfg.DATASET.IMAGE_SIZE))
#
# # Send data to device
# dummy_x = dummy_x.to("cuda")
#
# # Set model in inference mode
# model.eval()
#
# # Inference
# output = model(dummy_x)
#
# print(len(output[0]))
# print(output.shape)
