import pathmagic

import torch.nn as nn

from modules.block import build_block

from torchvision import models

assert pathmagic


def build_backbone(cfg):
    if cfg.MODEL.BACKBONE_NAME.lower() == 'nca':
        model = NCA(cfg)

    elif cfg.MODEL.BACKBONE_NAME.lower() == 'resnet18':

        model = models.resnet18(weights='DEFAULT')

        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, model.fc.in_features),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(model.fc.in_features,
                      cfg.MODEL.BACKBONE.NUM_CLASSES),
        )

    elif cfg.MODEL.BACKBONE_NAME.lower() == 'resnet50':

        model = models.resnet50(weights='DEFAULT')

        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, model.fc.in_features),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(model.fc.in_features,
                      cfg.MODEL.BACKBONE.NUM_CLASSES),
        )

    elif cfg.MODEL.BACKBONE_NAME.lower() == 'mobilenetv3':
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

    elif cfg.MODEL.BACKBONE_NAME.lower() == 'squeezenet':

        model = models.squeezenet1_0(weights='DEFAULT')

        # Freeze parameters
        for name, param in model.named_parameters():
            if("bn" not in name):
                param.requires_grad = False

        model.classifier._modules["1"] = nn.Conv2d(512,
                                                   cfg.MODEL.NUM_CLASSES,
                                                   kernel_size=(1, 1))
        model.num_classes = cfg.MODEL.NUM_CLASSES

    else:
        raise ValueError(f"{cfg.MODEL.BACKBONE_NAME.lower()} doesn't exists")

    return model


class NCA(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.arch = cfg.MODEL.BACKBONE_ARCH
        self.first_det_block = cfg.MODEL.FIRST_DET_BLOCK
        self.num_cls = cfg.DATASET.NUM_CLASSES
        self.clf_last_fmap = cfg.MODEL.CLF_FMAPOUT
        self.fe_last_fmap = cfg.MODEL.FE_FMAPOUT

        if cfg.MODEL.BACKBONE_MODE:
            self.fe = self.create_feature_extractor()
            self.clf = self.create_classifier()
            self.model = self.fe + self.clf
        else:
            self.model = self.create_feature_extractor()

    def create_feature_extractor(self):
        fe = nn.ModuleList()

        # First feature map == to original img size
        feature_map = self.cfg.DATASET.IMAGE_SIZE

        # Block counter
        self.num_block = 0

        # Building backbone/feature extractor
        while feature_map >= self.fe_last_fmap:

            # Get first block configuration
            feature_map, _, min_fts, exp_ratio, stride, \
                self.in_ch, out_ch = self.arch[self.num_block]

            # Adding a block
            fe += [
                build_block(self.cfg, feature_map, self.in_ch,
                            out_ch, stride, exp_ratio)
            ]

            # Get new feature map size
            feature_map = feature_map // stride

            # Update input features
            self.in_ch = out_ch

            # Counting num of blocks
            self.num_block += 1

        return fe

    def feature_extraction(self, x):
        feature_maps = []

        self.num_block = 0

        for layer in self.model:

            # Feature Extraction
            x = layer(x)

            # Only last three feature maps
            if self.num_block >= self.first_det_block:
                feature_maps.append(x)

            # Count next block
            self.num_block += 1

        return feature_maps

    def create_classifier(self):
        clf = nn.ModuleList()

        # Flatten features
        self.in_ch = self.in_ch * self.clf_last_fmap ** 2

        # Creating list of operations for classifier
        clf += [
                nn.AvgPool2d(kernel_size=(5, 5)),
                nn.Linear(in_features=self.in_ch, out_features=self.num_cls)
        ]

        return clf

    def classification(self, x):

        for layer in self.model:

            if isinstance(layer, nn.Linear):
                x = layer(x.flatten(1))

            else:
                x = layer(x)

            # print(x.size())

        return x

    def forward(self, x):

        if self.cfg.MODEL.BACKBONE_MODE:
            x = self.classification(x)
        else:
            x = self.feature_extraction(x)

        return x


# Backbone tests
# import torch
# from config import cfg
#
# x = torch.randn(1, 3, 320, 320)
# x = x.to("cuda")
#
# model = build_backbone(cfg)
# model = model.to("cuda")
#
# print(model(x))
# print(model(x).shape)
