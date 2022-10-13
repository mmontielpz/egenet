import torch.nn as nn
import numpy as np


class Metrics():

    def __init__(self, class_names):
        self.tot_classes = len(class_names)

        self.gt_classes = list([] for i in range(self.tot_classes))
        self.pred_classes = list([] for i in range(self.tot_classes))
        self.cm = np.zeros((self.tot_classes, self.tot_classes), dtype=int)
        self.sm = nn.Softmax(dim=0)

        self.tot_tp = 0
        self.tot_fp = 0
        self.tot_fn = 0
        self.tot_tn = 0

    def get_tot_cases(self):

        for class_idx in range(self.tot_classes):

            # Get cases for each class
            self.tot_tp += self.tp[class_idx]
            self.tot_fp += self.fp[class_idx]
            self.tot_fn += self.fn[class_idx]
            self.tot_tn += self.tn[class_idx]

    def compute_classification(self, target, pred):
        classification = (pred == target)
        return classification

    def compute_class_recall(self, class_idx):
        return self.tp[class_idx] / (self.tp[class_idx] + self.fn[class_idx])

    def compute_class_prec(self, class_idx):
        return self.tp[class_idx] / (self.tp[class_idx] + self.fp[class_idx])

    def compute_class_tnr(self, class_idx):
        return self.tn[class_idx] / (self.tn[class_idx] + self.fp[class_idx])

    def compute_class_ba(self, class_idx):
        tnr = self.compute_class_tnr(class_idx)
        tpr = self.compute_class_recall(class_idx)
        return (tnr + tpr) / 2

    def compute_class_f1score(self, class_idx):
        ppv = self.compute_class_prec(class_idx)
        tpr = self.compute_class_recall(class_idx)
        return (ppv * tpr) / (ppv + tpr)

    def compute_tot_accuracy(self):
        return (self.tot_tp + self.tot_tn) / (self.tot_tp + self.tot_tn + self.tot_fp + self.tot_fn)

    def compute_class_accuracy(self, class_idx):
        return (self.tp[class_idx] + self.tn[class_idx]) / (self.tp[class_idx] + self.tn[class_idx] + self.fp[class_idx] + self.fn[class_idx])

    def add_samples(self, model_output, targets):

        # Iterate each sample of batch
        for i in range(len(model_output)):

            # Get ground truth target
            label = targets[i]
            label = label.item()

            # Get model prediction
            pred = self.make_prediction(model_output[i])

            # Update confusion matrix
            self.cm[label, pred] += 1

    def make_prediction(self, model_out):

        # Get top prediction of output model
        probs = self.sm(model_out)
        _, y_pred = probs.topk(1)

        return y_pred.item()

    def get_cm_cases(self):

        self.tp = np.diag(self.cm)
        self.fp = self.cm.sum(axis=0) - self.tp
        self.fn = self.cm.sum(axis=1) - self.tp
        self.tn = self.cm.sum() - (self.tp + self.fp + self.fn)
