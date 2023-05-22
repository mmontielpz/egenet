import sys
import math
import torch
import torch.nn as nn

import pandas as pd
import numpy as np

from sklearn.metrics import confusion_matrix


class Metrics:

    def __init__(self):

        self.gt = []
        self.pred = []

        # self.thresholds = np.arange(0.0, 1.05, 0.05)

    def add_samples(self, logits, targets):

        # Convert the gt labels tensor to a numpy array
        targets = targets.cpu().detach().numpy()

        # Get model prediction
        pred = torch.softmax(logits, dim=1)

        # Get model predicted classes
        pred = torch.argmax(pred, dim=1)

        # Convert the predicted probabilities tensor to a numpy array
        pred = pred.cpu().detach().numpy()

        # Save gt and predictions
        self.gt += targets.tolist()
        self.pred += pred.tolist()

    def get_confusion_matrix(self, threshold=0.5):
        gt_binary = np.array(self.gt)
        pred_binary = np.array(self.pred) >= threshold

        # Generate the confusion matrix
        return confusion_matrix(gt_binary, pred_binary)

    def get_cm_cases(self):

        # Get confusion matrix
        cm = self.get_confusion_matrix()

        self.tp = np.diag(cm)
        self.fp = cm.sum(axis=0) - self.tp
        self.fn = cm.sum(axis=1) - self.tp
        self.tn = cm.sum() - (self.tp + self.fp + self.fn)

    def get_class_tp(self, class_idx):
        return self.tp[class_idx]

    def get_class_fp(self, class_idx):
        return self.fp[class_idx]

    def get_class_tn(self, class_idx):
        return self.tn[class_idx]

    def get_class_fn(self, class_idx):
        return self.fn[class_idx]

    def compute_class_rec(self, class_idx):
        if self.tp[class_idx] == 0 and self.fn[class_idx] == 0:
            return 0.0

        recall = self.tp[class_idx] / (self.tp[class_idx] + self.fn[class_idx])

        if math.isnan(recall):
            recall = 0.0

        return recall

    def compute_class_prec(self, class_idx):
        if self.tp[class_idx] == 0 and self.fp[class_idx] == 0:
            return 0.0

        prec = self.tp[class_idx] / (self.tp[class_idx] + self.fp[class_idx])

        if math.isnan(prec):
            prec = 0.0

        return prec

    def compute_class_f1score(self, class_idx):
        ppv = self.compute_class_prec(class_idx)
        tpr = self.compute_class_rec(class_idx)

        if ppv == 0 and tpr == 0:
            return 0.0

        # Compute f1-score
        f1score = ((ppv * tpr) / (ppv + tpr)) * 2

        if math.isnan(f1score):
            f1score = 0.0

        return f1score

    def compute_binary_class_ovr(self):

        # Getting the number of classes
        print(self.cm)
        sys.exit()

        # Derive binary classification tasks using OvR approach
        # binary_tasks = []
        # for i in range(num_classes):

            # Treat samples belonging to class i as positive, others as negative
            # binary_task = np.zeros(confusion_matrix.shape)
            # binary_task[i, :] = 1  # Set row i as positive samples
            # binary_task[i, i] = 0  # Exclude true positives from negative samples
            # binary_tasks.append(binary_task)
