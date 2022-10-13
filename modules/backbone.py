import pathmagic
import torch.nn as nn
from modules.block import build_block, LinearBlock

from torchvision import models

assert pathmagic


def build_backbone(cfg):
    if cfg.MODEL.BACKBONE.NAME.lower() == 'efficientnetv2':
        model = EfficientNetV2(cfg)

    elif cfg.MODEL.BACKBONE.NAME.lower() == 'resnet18':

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

    elif cfg.MODEL.BACKBONE.NAME.lower() == 'resnet50':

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

    elif cfg.MODEL.BACKBONE.NAME.lower() == 'mobilenetv3':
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
                      out_features=cfg.MODEL.BACKBONE.NUM_CLASSES),
        )

    else:
        raise ValueError("This backbone doesn't exists")

    return model


class EfficientNetV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.feature_map = cfg.MODEL.IMAGE_SIZE
        self.exp = cfg.MODEL.BACKBONE.EXP
        self.many_samples = cfg.MODEL.BACKBONE.MANY_SAMPLES

        self.fmapout = cfg.MODEL.BACKBONE.OUTPUT_SIZE
        self.in_fts = cfg.MODEL.BACKBONE.INPUT_FEATURES
        self.out_fts = cfg.MODEL.BACKBONE.OUTPUT_FEATURES

        self.num_cls = cfg.MODEL.BACKBONE.NUM_CLASSES
        self.fe = self.create_feature_extractor()
        self.clf = self.create_classifier()
        self.model = self.fe + self.clf

    def create_feature_extractor(self):
        fe = nn.ModuleList()

        self.out_fts = self.in_fts * self.exp
        stride = 1
        padding = 1
        count = 0

        while self.feature_map > self.fmapout:

            count += 1

            # Change stride size
            if count >= 2:
                stride = 2

                # Check if feature map is divisible by 2
                remainder = self.feature_map % 2
                is_divisible = remainder == 0

                if is_divisible:
                    padding = 1
                else:
                    padding = 0

                # Adding Block
                fe += [
                    build_block(self.cfg, self.in_fts, self.out_fts,
                                stride, padding, self.many_samples, self.exp)
                ]

                # Setting new input features as before output features
                self.in_fts = self.out_fts
                self.out_fts = self.in_fts * self.exp

                # Calculate new feature map
                self.feature_map = self.feature_map // stride

        self.out_fts = self.in_fts

        return fe

    def create_classifier(self):

        # Getting output features to flatten
        self.in_fts = self.out_fts * self.feature_map ** 2
        self.out_fts = self.in_fts // 4

        # Classifier
        clf = nn.ModuleList()
        clf_layer = 0

        while self.feature_map > 1:

            clf_layer += 1

            clf += [
                LinearBlock(self.in_fts, self.out_fts)
            ]

            self.in_fts = self.out_fts
            self.out_fts = self.in_fts // 2

            self.feature_map = self.feature_map // 2

        # Flatten final out fts
        self.out_fts = self.in_fts
        self.out_fts = self.out_fts * self.feature_map ** 2

        # Adding last linear layer
        clf += [
            nn.Linear(self.out_fts, self.out_fts),
            nn.SiLU(),
            nn.Dropout(),
            nn.Linear(self.out_fts, self.num_cls),
        ]

        return clf

    def forward(self, x):

        for layer in self.model:

            if isinstance(layer, LinearBlock):
                x = layer(x.flatten(1))
            else:
                x = layer(x)

        return x


# Backbone tests
# import torch
# from config import cfg
#
# x = torch.randn(1, 3, 224, 224)
# model = build_backbone(cfg)
# print(model(x).shape)
