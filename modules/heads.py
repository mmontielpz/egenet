import pathmagic

from torch import nn
from modules.block import EffConv

assert pathmagic


class DetectorHead(nn.Module):
    def __init__(self, fmap, last_fmapout, num_anchors, num_cls, fts):
        super().__init__()

        self.fmap = fmap
        self.num_anchors = num_anchors
        self.num_cls = num_cls
        self.fts = fts
        self.last_fmapout = last_fmapout

        self.classifier_head = self.build_classifier()
        self.bbox_head = self.build_bbox_predictor()

    def build_classifier(self):
        clf = nn.ModuleList()

        # Reduce flatten fts to half (pooling size reduction)
        flatten_fts = self.fts * self.fmap ** 2

        # print(f'build clf (fts): {self.fts}')
        # print(f'build clf (fmap): {self.fmap}')
        # print(f'flatten fts (clf): {flatten_fts}')

        if self.fmap > 7:
            clf += [EffConv(self.fts, self.fts)]

        elif self.fmap < 5:
            clf += [nn.Conv2d(self.fts, self.fts, kernel_size=1)]
        else:
            clf += [nn.Conv2d(self.fts, self.fts, kernel_size=3,
                                    stride=2, padding=1, bias=False)]

        # Create list of operations for classifier
        clf += [
            EffConv(self.fts, self.fts),
            nn.BatchNorm2d(self.fts),
            nn.LeakyReLU(),
            nn.Linear(flatten_fts, self.num_anchors * self.num_cls)
        ]

        return clf

    def build_bbox_predictor(self):
        bbox_pred = nn.ModuleList()

        # Reduce flatten fts to half (pooling size reduction)
        flatten_fts = self.fts * self.fmap ** 2

        # print(f'build bbox (fts): {self.fts}')
        # print(f'build bbox (fmap): {self.fmap}')
        # print(f'flatten fts (bbox): {flatten_fts}')

        if self.fmap > 7:
            bbox_pred += [EffConv(self.fts, self.fts)]

        elif self.fmap < 5:
            bbox_pred += [nn.Conv2d(self.fts, self.fts, kernel_size=1)]
        else:
            bbox_pred += [nn.Conv2d(self.fts, self.fts, kernel_size=3,
                                    stride=2, padding=1, bias=False)]

        # Create list of operations for bbox predictor
        bbox_pred += [
            nn.BatchNorm2d(self.fts),
            nn.LeakyReLU(),
            nn.Linear(flatten_fts, self.num_anchors * 4)
        ]

        return bbox_pred

    def bbox_prediction(self, x):

        for layer in self.bbox_head:

            print('bbox pred')
            print(x.size())

            if isinstance(layer, nn.Linear):
                x = layer(x.flatten(1))
            else:
                x = layer(x)

        return x

    def classification(self, x):

        for layer in self.classifier_head:

            print('clf pred')
            print(x.size())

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
