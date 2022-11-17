import math
import torch.nn as nn
import numpy as np


class CMetrics:

    def __init__(self, class_names):
        self.tot_classes = len(class_names)

        self.pred_class_values = list([] for i in range(self.tot_classes))
        self.prob_class_values = list([] for i in range(self.tot_classes))

        self.gt_values = []
        self.pred_values = []
        self.prob_values = []

        self.cm = np.zeros((self.tot_classes, self.tot_classes), dtype=int)
        self.sm = nn.Softmax(dim=0)

    def get_cm_cases(self):

        self.tp = np.diag(self.cm)
        self.fp = self.cm.sum(axis=0) - self.tp
        self.fn = self.cm.sum(axis=1) - self.tp
        self.tn = self.cm.sum() - (self.tp + self.fp + self.fn)

    def get_class_tp(self, class_idx):
        return self.tp[class_idx]

    def get_class_fp(self, class_idx):
        return self.fp[class_idx]

    def get_class_tn(self, class_idx):
        return self.tn[class_idx]

    def get_class_fn(self, class_idx):
        return self.fn[class_idx]

    def compute_classification(self, target, pred):
        classification = (pred == target)
        return classification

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

    def compute_class_fpr(self, class_idx):
        if self.fp[class_idx] == 0 and self.tn[class_idx] == 0:
            return 0.0

        fpr = self.fp[class_idx] / (self.fp[class_idx] + self.tn[class_idx])

        if math.isnan(fpr):
            fpr = 0.0

        return fpr

    def compute_class_tnr(self, class_idx):
        return self.tn[class_idx] / (self.tn[class_idx] + self.fp[class_idx])

    def compute_class_ba(self, class_idx):
        tnr = self.compute_class_tnr(class_idx)
        tpr = self.compute_class_rec(class_idx)
        return (tnr + tpr) / 2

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
        return (self.tp[class_idx] + self.tn[class_idx]) / (self.tp[class_idx] + self.tn[class_idx] + self.fp[class_idx] + self.fn[class_idx])

    def add_samples(self, model_output, targets):

        # Iterate each sample of batch
        for i in range(len(model_output)):

            # Get ground truth target
            label = targets[i]
            label = label.item()

            # Get model prediction
            prob_pred, pred = self.make_prediction(model_output[i])

            # Save actual and predicted values
            self.gt_values += [label]
            self.pred_values += [pred]
            self.prob_values += [prob_pred]

            # Update confusion matrix
            self.cm[label, pred] += 1

    def make_prediction(self, model_out):

        # Get top prediction of output model
        probs = self.sm(model_out)
        y_prob, y_pred = probs.topk(1)

        return y_prob.item(), y_pred.item()


class DMetrics:

    def __init__(self, class_names):
        self.tot_classes = len(class_names)

        self.pred_class_values = list([] for i in range(self.tot_classes))
        self.prob_class_values = list([] for i in range(self.tot_classes))

        self.gt_values = []
        self.pred_values = []
        self.prob_values = []

        self.cm = np.zeros((self.tot_classes, self.tot_classes), dtype=int)
        self.sm = nn.Softmax(dim=0)

    def get_cm_cases(self):

        self.tp = np.diag(self.cm)
        self.fp = self.cm.sum(axis=0) - self.tp
        self.fn = self.cm.sum(axis=1) - self.tp
        self.tn = self.cm.sum() - (self.tp + self.fp + self.fn)

    def get_class_tp(self, class_idx):
        return self.tp[class_idx]

    def get_class_fp(self, class_idx):
        return self.fp[class_idx]

    def get_class_tn(self, class_idx):
        return self.tn[class_idx]

    def get_class_fn(self, class_idx):
        return self.fn[class_idx]

    def compute_classification(self, target, pred):
        classification = (pred == target)
        return classification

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

    def compute_class_fpr(self, class_idx):
        if self.fp[class_idx] == 0 and self.tn[class_idx] == 0:
            return 0.0

        fpr = self.fp[class_idx] / (self.fp[class_idx] + self.tn[class_idx])

        if math.isnan(fpr):
            fpr = 0.0

        return fpr

    def compute_class_tnr(self, class_idx):
        return self.tn[class_idx] / (self.tn[class_idx] + self.fp[class_idx])

    def compute_class_ba(self, class_idx):
        tnr = self.compute_class_tnr(class_idx)
        tpr = self.compute_class_rec(class_idx)
        return (tnr + tpr) / 2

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
        return (self.tp[class_idx] + self.tn[class_idx]) / (self.tp[class_idx] + self.tn[class_idx] + self.fp[class_idx] + self.fn[class_idx])

    def add_samples(self, model_output, targets):

        # Iterate each sample of batch
        for i in range(len(model_output)):

            # Get ground truth target
            label = targets[i]
            label = label.item()

            # Get model prediction
            prob_pred, pred = self.make_prediction(model_output[i])

            # Save actual and predicted values
            self.gt_values += [label]
            self.pred_values += [pred]
            self.prob_values += [prob_pred]

            # Update confusion matrix
            self.cm[label, pred] += 1

    def make_prediction(self, model_out):

        # Get top prediction of output model
        probs = self.sm(model_out)
        y_prob, y_pred = probs.topk(1)

        return y_prob.item(), y_pred.item()
