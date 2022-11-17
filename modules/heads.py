import pathmagic

from torch import nn
from modules.block import EffConv

assert pathmagic


class DetectorHead(nn.Module):
    def __init__(self, fmap, last_fmapout, num_cls, fts):
        super().__init__()

        self.fmap = fmap
        self.num_cls = num_cls
        self.fts = fts
        self.last_fmapout = last_fmapout

        self.classifier_head = self.build_classifier()
        self.bbox_head = self.build_bbox_predictor()


    def build_classifier(self):
        clf = nn.ModuleList()

        # Check feature map
        if (self.fmap // 2) > self.last_fmapout:

            # Reduce flatten fts to half (pooling size reduction)
            flatten_fts = (self.fts * (self.fmap // 2) ** 2)

            # Create list of operations for classifier
            clf += [
                EffConv(self.fts, self.fts),
                nn.BatchNorm2d(self.fts),
                nn.LeakyReLU(),
                nn.AvgPool2d(kernel_size=(2, 2)),
                nn.Linear(flatten_fts, self.num_cls)
            ]

        else:
            # Calculate flatten fts
            flatten_fts = (self.fts * self.fmap ** 2)

            # Create list of operations for classifier
            clf += [
                EffConv(self.fts, self.fts),
                nn.BatchNorm2d(self.fts),
                nn.LeakyReLU(),
                nn.Linear(flatten_fts, self.num_cls)
            ]

        return clf

    def build_bbox_predictor(self):
        bbox_pred = nn.ModuleList()

        # Check feature map
        if (self.fmap // 2) > self.last_fmapout:

            # Reduce flatten fts to half (pooling size reduction)
            flatten_fts = (self.fts * (self.fmap // 2) ** 2)

            # Create list of operations for bbox predictor
            bbox_pred += [
                EffConv(self.fts, self.fts),
                nn.BatchNorm2d(self.fts),
                nn.LeakyReLU(),
                nn.AvgPool2d(kernel_size=(2, 2)),
                nn.Linear(flatten_fts, 4)
            ]

        else:
            # Calculate flatten fts
            flatten_fts = (self.fts * self.fmap ** 2)

            # Create list of operations for bbox predictor
            bbox_pred += [
                EffConv(self.fts, self.fts),
                nn.BatchNorm2d(self.fts),
                nn.LeakyReLU(),
                nn.Linear(flatten_fts, 4)
            ]

        return bbox_pred

    def bbox_prediction(self, x):

        for layer in self.bbox_head:

            if isinstance(layer, nn.Linear):
                x = layer(x.flatten(1))
            else:
                x = layer(x)

        return x

    def classification(self, x):

        for layer in self.classifier_head:

            if isinstance(layer, nn.Linear):
                x = layer(x.flatten(1))
            else:
                x = layer(x)

        return x


    def forward(self, x):

        # Classification task
        cls_pred = self.classification(x)

        # Regression task
        bbox_pred = self.bbox_prediction(x)

        return cls_pred, bbox_pred
