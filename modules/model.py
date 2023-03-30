import pathmagic

import torch.nn as nn

from torchvision import models

from modules.block import LWTBlock

assert pathmagic


def build_model(cfg):

    if cfg.MODEL.NAME.lower() == 'egenet':
        model = EGENet(cfg)

    elif cfg.MODEL.NAME.lower() == 'mobilenetv3':
        model = models.mobilenet_v3_small(weights='DEFAULT')

        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.classifier[-1] = nn.Sequential(
            nn.Linear(in_features=model.classifier[-1].in_features,
                      out_features=model.classifier[-1].in_features),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(in_features=model.classifier[-1].in_features,
                      out_features=cfg.DATASET.NUM_CLASSES),
        )

    elif cfg.MODEL.NAME.lower() == 'shufflenetv2':
        model = models.shufflenet_v2_x1_0()

        # Freeze parameters
        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, model.fc.in_features),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(model.fc.in_features,
                      cfg.DATASET.NUM_CLASSES),
        )

    elif cfg.MODEL.NAME.lower() == 'squeezenet':
        model = models.squeezenet1_0()

        # Freeze parameters
        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.classifier._modules["1"] = nn.Conv2d(512,
                                                   cfg.DATASET.NUM_CLASSES,
                                                   kernel_size=(1, 1))
        model.num_classes = cfg.DATASET.NUM_CLASSES

    else:
        raise ValueError(f"{cfg.MODEL.NAME.lower()} doesn't exists")

    return model


class EGENet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.arch = cfg.MODEL.ARCH
        self.num_cls = cfg.DATASET.NUM_CLASSES
        self.clf_last_fmap = cfg.MODEL.CLF_FMAPOUT
        self.fe_last_fmap = cfg.MODEL.FE_FMAPOUT

        self.fe = self.create_feature_extractor()
        self.clf = self.create_classifier()

        self.model = self.fe + self.clf
        self.model = nn.ModuleList(self.model)

    def create_feature_extractor(self):
        fe = list()

        # First feature map == to original img size
        feature_map = self.cfg.DATASET.IMAGE_SIZE

        # Block counter
        self.num_block = 0

        # Building feature extractor
        while feature_map >= self.fe_last_fmap:

            # Get first block configuration
            feature_map, min_fts, exp_ratio, stride, \
                self.in_ch, out_ch = self.arch[self.num_block]

            # Adding a block
            fe += [
                LWTBlock(feature_map, self.in_ch, out_ch, stride, exp_ratio)
            ]

            # Get new feature map size
            feature_map = feature_map // stride

            # Update input features
            self.in_ch = out_ch

            # Counting num of blocks
            self.num_block += 1

        return fe

    def create_classifier(self):
        clf = list()

        # Flatten features
        self.in_ch = self.in_ch * self.clf_last_fmap ** 2

        # Creating list of operations for classifier
        clf += [
            nn.AvgPool2d(kernel_size=(5, 5), stride=2),
            nn.Linear(in_features=self.in_ch, out_features=self.num_cls)
        ]

        return clf

    def forward(self, x):

        for layer in self.model:

            if isinstance(layer, nn.Linear):
                x = layer(x.flatten(1))
            else:
                x = layer(x)

        return x


# Test Model

# import torch
# from config import cfg
#
# # Data configuration
# # cfg.DATASET.IMAGE_SIZE = 320
# cfg.DATASET.IMAGE_SIZE = 256
# cfg.DATASET.BATCH_SIZE = 1
#
# # Build model
# model = NCA(cfg)
#
# # Send model to device
# modle = model.to("cuda")
#
# # Creating dummy data
# dummy_x = torch.rand(size=(cfg.DATASET.BATCH_SIZE, 3,
#                            cfg.DATASET.IMAGE_SIZE, cfg.DATASET.IMAGE_SIZE))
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
# print(output.shape)
# print(output)
