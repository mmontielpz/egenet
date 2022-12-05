import pathmagic

from torch import nn

from modules.heads import DetectorHead


assert pathmagic


def build_detector(cfg):
    if cfg.MODEL.DETECTOR_NAME.lower() == 'reg':
        model = RegDet(cfg)
    else:
        raise ValueError(f"{cfg.MODEL.DETECTOR_NAME.lower()} doesn't exists")

    return model


class RegDet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.num_anchors = cfg.ANCHORS.NUM_ANCHORS
        self.num_classes = cfg.DATASET.NUM_CLASSES
        self.arch_blocks = cfg.MODEL.BACKBONE_ARCH[cfg.MODEL.FIRST_DET_BLOCK:]
        self.last_fmapout = cfg.MODEL.FE_FMAPOUT
        self.heads = self.create_heads()

    def create_heads(self):
        heads = nn.ModuleList()

        # For each feature map create a detector head
        for block in self.arch_blocks:

            print("create head")
            print(block)

            # Getting block components
            fmap = block[0]
            num_anchors = block[1]
            out_ch = block[-1]

            # Adding a detector head
            heads += [
                DetectorHead(fmap, self.last_fmapout,
                             num_anchors, self.num_classes, out_ch)
            ]

        return heads

    def forward(self, x):
        cls_preds = []
        bbox_preds = []

        for x, head in zip(x, self.heads):

            print(f'input head: {x.size()}')

            # Classification and bbox prediction for N feature map
            cls_pred, bbox_pred = head(x)

            # Saving detection results
            cls_preds.append(cls_pred)
            bbox_preds.append(bbox_pred)

        return cls_preds, bbox_preds


### Test Detector Head ###

# import torch
# from config import cfg
#
# # Set detector mode
# cfg.MODEL.DETECTOR_MODE = True
#
# # Build model
# model = RegDet(cfg)
#
# # Send model to device
# model = model.to("cuda")
#
# # Creating dummy data
# dummy_x = torch.rand(size=(3, cfg.DATASET.IMAGE_SIZE, cfg.DATASET.IMAGE_SIZE))
#
# # Send data to device
# dummy_x = dummy_x.to("cuda")
#
# # Set model in inference mode
# model.eval()
#
# # Inference
# output = model(dummy_x.unsqueeze(0))
#
# print(output)
# print(output.shape)
