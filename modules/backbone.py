import pathmagic

import torch.nn as nn

from modules.block import (
        build_block, get_block_ops
)

from torchvision import models

assert pathmagic


def build_backbone(cfg):
    if cfg.MODEL.BACKBONE_NAME.lower() == 'nca':
        model = NCA(cfg)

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


class NCA(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.feature_map = cfg.DATASET.IMAGE_SIZE
        self.init_exp_ratio = cfg.MODEL.INIT_EXP_RATIO
        self.exp_ratio = cfg.MODEL.EXP_RATIO
        self.max_fts = cfg.MODEL.MAX_FEATURES
        self.min_fts = self.max_fts // cfg.MODEL.MIN_FEATURES_RATIO
        # self.fmap_blocks = cfg.MODEL.FMAPOUT_BLOCKS

        self.clf_last_fmap = cfg.MODEL.CLF_FMAPOUT
        self.fe_last_fmap = cfg.MODEL.FE_FMAPOUT

        self.in_fts = 3
        self.red_ratio = 1
        self.stride = 1
        self.num_block = 1
        self.bottleneck = False

        if cfg.MODEL.BACKBONE_MODE:
            self.num_cls = cfg.DATASET.NUM_CLASSES
            self.fe = self.create_feature_extractor()
            self.clf = self.create_classifier()
            self.model = self.fe + self.clf
        else:
            self.model = self.create_feature_extractor()


    def create_feature_extractor(self):
        fe = nn.ModuleList()

        # First out fts
        self.out_fts = self.in_fts

        # Building backbone/feature extractor
        while (self.feature_map // 2) >= self.fe_last_fmap:

            # Getting block operations
            self.bottleneck, self.stride, self.exp_ratio, self.out_fts = get_block_ops(
                    self.num_block, self.bottleneck, self.max_fts, self.min_fts, self.out_fts,
                    self.stride, self.init_exp_ratio, self.exp_ratio, self.red_ratio)

            # Adding a block
            fe += [
                    build_block(self.cfg, self.feature_map, self.in_fts, self.out_fts,
                        self.stride, self.exp_ratio)
                    ]

            # Get new feature map size
            self.feature_map = self.feature_map // self.stride

            # Update input features
            self.in_fts = self.out_fts

            # Counting num of blocks
            self.num_block += 1

        # Setting total num of blocks
        self.tot_block = self.num_block

        return fe

    def create_classifier(self):
        clf = nn.ModuleList()

        # Flatten features
        self.in_fts = self.in_fts * self.clf_last_fmap ** 2

        # Creating list of operations for classifier
        clf += [
                # nn.AdaptiveAvgPool2d(self.clf_last_fmap),
                nn.AvgPool2d(kernel_size=(3, 3)),
                nn.Linear(in_features=self.in_fts, out_features=self.num_cls)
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

# x = torch.randn(1, 3, 224, 224)
# x = x.to("cuda")

# model = build_backbone(cfg)
# model = model.to("cuda")

# print(model(x))
# print(model(x).shape)
