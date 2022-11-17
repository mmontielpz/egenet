import pathmagic

from torch import nn

from modules.heads import DetectorHead


assert pathmagic


class RegDet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg.DATASET.NUM_CLASSES
        self.feature_maps = cfg.MODEL.FEATURE_MAPS
        self.heads = self.create_heads()

    def create_heads(self):
        heads = nn.ModuleList()

        # For each feature map create a detector head
        for feature_map in self.feature_maps:

            # Get its in ch and out ch

            # Adding a detector head
            heads += [
                DetectorHead(in_ch, out_ch)
            ]

        return heads

    def forward(self, x):

        for head in self.heads:

            print(head)

            x = head(x)

        return x


### Test Detector Head ###

import torch
from config import cfg

# Set detector mode
cfg.MODEL.DETECTOR_MODE = True

# Build model
model = RegDet(cfg)

# Send model to device
model = model.to("cuda")

# Creating dummy data
dummy_x = torch.rand(size=(3, cfg.DATASET.IMAGE_SIZE, cfg.DATASET.IMAGE_SIZE))

# Send data to device
dummy_x = dummy_x.to("cuda")

# Set model in inference mode
model.eva()

# Inference
output = model(dummy_x.unsqueeze(0))

print(output)
print(output.shape)
