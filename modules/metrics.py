import sys
import math
import torch
import torch.nn as nn

import pandas as pd
import numpy as np

from sklearn.metrics import roc_curve, auc


class Metrics:

    def __init__(self, class_names):

        self.tot_classes = len(class_names)

        self.gt_values = []
        self.logits_values = []
        self.pred_values = []
        self.prob_values = []

        self.cm = np.zeros((self.tot_classes, self.tot_classes), dtype=int)
        self.sm = nn.Softmax(dim=0)

        self.thresholds = np.arange(0.0, 1.05, 0.05)

    def get_cm_cases(self):

        self.tp = np.diag(self.cm)
        self.fp = self.cm.sum(axis=0) - self.tp
        self.fn = self.cm.sum(axis=1) - self.tp
        self.tn = self.cm.sum() - (self.tp + self.fp + self.fn)

    def add_samples(self, logits, targets):

        # Iterate each sample of batch
        for i in range(len(logits)):

            # Get ground truth target
            label = targets[i]
            label = label.item()

            # Get model prediction
            prob_pred, pred = self.get_prediction(logits[i])

            # Save actual and predicted values
            self.gt_values.append(label)
            self.logits_values.append(logits[i].detach().cpu().numpy())
            self.pred_values.append(pred)
            self.prob_values.append(prob_pred)

            # Update confusion matrix
            self.cm[label, pred] += 1

    def get_prediction(self, logits, threshold=0.0):

        # Get model prediction
        probs = self.sm(logits)

        # Get top prediction of output model
        y_prob, y_pred = probs.topk(1)

        if probs.requires_grad:
            return probs.detach().numpy, y_pred
        else:
            return probs.cpu().numpy(), y_pred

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

    def compute_class_accuracy(self, class_idx):
        class_total = self.tp[class_idx] + self.fn[class_idx]
        class_correct = self.tp[class_idx]

        if class_total == 0:
            return 0.0

        accuracy = class_correct / class_total

        return accuracy

    def compute_total_accuracy(self):
        total_samples = len(self.gt_values)
        correct_predictions = np.sum(np.diag(self.cm))
        total_accuracy = correct_predictions / total_samples

        return total_accuracy

    def get_auroc(self):
        # Compute predicted probabilities for each class
        logits = np.array(self.logits_values)
        logits = torch.from_numpy(logits)
        class_probs = self.sm(logits)

        # Convert the ground truth array to one-hot encoding
        num_classes = np.max(self.gt_values) + 1
        one_hot_gt = np.eye(num_classes)[self.gt_values]

        # Initialize variables to store the false positive rate, true positive rate, and AUROC scores for each class
        fpr = dict()
        tpr = dict()
        auroc = dict()

        for class_idx in range(num_classes):

            # Get the ground truth and predicted probabilities for the specific class
            gt = one_hot_gt[:, class_idx]
            probs = class_probs[:, class_idx]

            # Sort the probabilities and ground truth in descending order
            sorted_indices = np.argsort(-probs)
            sorted_probs = probs[sorted_indices]
            sorted_gt = gt[sorted_indices]

            # Compute the number of positive samples
            num_positives = np.sum(gt)

            # Initialize variables to compute true positive and false positive counts
            tp_count = 0
            fp_count = 0

            # Initialize variables to store false positive rate and true positive rate
            fpr[class_idx] = []
            tpr[class_idx] = []

            # Iterate over the sorted probabilities to compute true positive and false positive counts
            for i, prob in enumerate(sorted_probs):
                if sorted_gt[i] == 1:
                    tp_count += 1
                else:
                    fp_count += 1

                # Compute false positive rate and true positive rate
                fpr_val = fp_count / (len(sorted_probs) - num_positives)
                tpr_val = tp_count / num_positives

                fpr[class_idx].append(fpr_val)
                tpr[class_idx].append(tpr_val)

            # Convert lists to arrays
            fpr[class_idx] = np.array(fpr[class_idx])
            tpr[class_idx] = np.array(tpr[class_idx])

            # Compute the AUROC score for the specific class using the trapezoidal rule
            # auroc[class_idx] = self.rectangle_integration(fpr[class_idx], tpr[class_idx])
            auroc[class_idx] = np.trapz(tpr[class_idx], fpr[class_idx])

        # Compute the average AUROC score across all classes
        # average_auroc = np.mean(list(auroc.values()))
        return auroc, tpr, fpr

    def rectangle_integration(self, x, y):

        # Compute the width of each rectangle
        width = np.diff(x)

        # Compute the height of each rectangle
        height = y[:-1]

        # Compute the area of each rectangle
        area = width * height

        # Compute the total area under the curve using the rectangle method
        total_area = np.sum(area)

        return total_area
