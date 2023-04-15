import math
import torch.nn as nn

import pandas as pd
import numpy as np


class Metrics:

    def __init__(self, class_names):

        self.tot_classes = len(class_names)

        self.gt_values = []
        self.pred_values = []
        self.prob_values = []

        self.cm = np.zeros((self.tot_classes, self.tot_classes), dtype=int)
        self.sm = nn.Softmax(dim=0)

        self.thresholds = np.arange(0.0, 1.05, 0.05)

    def compute_class_roc(self, class_idx, debug=False):

        for th in self.thresholds:

            # Compute class observations
            tp, fp, tn, fn = self.compute_class_observations(class_idx,
                                                             th)

            if debug:
                print()
                print("[DEBUG] Class Observations")
                print(f'[DEBUG] TH: {th}')
                print(f'[DEBUG] TP: {tp}')
                print(f'[DEBUG] FP: {fp}')
                print(f'[DEBUG] TN: {tn}')
                print(f'[DEBUG] FN: {fn}')
                print()

    def get_tot_cases(self):
        self.tot_tp = 0
        self.tot_fp = 0
        self.tot_tn = 0
        self.tot_fn = 0

        for class_idx in range(self.tot_classes):

            # Get cases for each class
            tp, fp, tn, fn = self.compute_class_observations(class_idx)
            self.tot_tp += tp
            self.tot_fp += fp
            self.tot_tn += tn
            self.tot_fn += fn

    """
    def compute_multiclass_observations(self, threshold):

        # Apply threshold to prediction probabilities
        y_pred = (self.prob_values > threshold).astype(int)

        # Reshape y_pred_probs to have shape (n_samples, num_classes)
        # y_pred_probs = self.prob_values.reshape(self.gt_values.shape[0], -1)

        # Compute TP, FP, TN, FN for each class
        tp = np.sum((self.gt_values == 1) & (y_pred == 1), axis=0)
        fp = np.sum((self.gt_values == 0) & (y_pred == 1), axis=0)
        tn = np.sum((self.gt_values == 0) & (y_pred == 0), axis=0)
        fn = np.sum((self.gt_values == 1) & (y_pred == 0), axis=0)

        return tp, fp, tn, fn

    def compute_multiclass_observations(self):

        # Convert to np arrays
        gt_values = np.asarray(self.gt_values)
        prob_values = np.asarray(self.prob_values)

        # Initialize arrays to store class observations
        tp = np.zeros((self.tot_classes, len(self.thresholds)))
        fp = np.zeros((self.tot_classes, len(self.thresholds)))
        tn = np.zeros((self.tot_classes, len(self.thresholds)))
        fn = np.zeros((self.tot_classes, len(self.thresholds)))

        # Iterate over threshold values
        for i, threshold in enumerate(self.thresholds):

            # Reshape probs to have shape (n_samples, num_classes)
            y_pred_probs = prob_values.reshape(gt_values.shape[0],
                                                    -1)
            # y_pred_probs = y_pred_probs.reshape(y_true.shape[0], -1)

            # Apply thresholding to predicted class probabilities
            y_pred_thresholded = (y_pred_probs >= threshold).astype(int)

            # Compute class observations for each class
            for c in range(self.tot_classes):

                tp[c, i] = np.sum((self.gt_values == c) & (y_pred_thresholded[:, c] == 1))
                fp[c, i] = np.sum((self.gt_values != c) & (y_pred_thresholded[:, c] == 1))
                tn[c, i] = np.sum((self.gt_values != c) & (y_pred_thresholded[:, c] == 0))
                fn[c, i] = np.sum((self.gt_values == c) & (y_pred_thresholded[:, c] == 0))

        return tp, fp, tn, fn
    """

    # TODO: template
    def compute_multiclass_observations(self):
        gt_values = np.asarray(self.gt_values)

        col_names = ["class id", "th", "tp", "fp", "tn", "fn"]
        df_obvs = pd.DataFrame(columns=col_names)

        for threshold in self.thresholds:

            # Apply threshold to prediction probabilities and get class labels
            y_pred = (self.prob_values > threshold).argmax(axis=1)

            for c in range(self.tot_classes):

                # Compute TP, FP, TN, FN for class c
                tp = np.sum((gt_values == c) & (y_pred == c))
                fp = np.sum((gt_values != c) & (y_pred == c))
                tn = np.sum((gt_values != c) & (y_pred != c))
                fn = np.sum((gt_values == c) & (y_pred != c))

                df_obvs = df_obvs.append(
                    pd.DataFrame([[c, threshold, tp, fp, tn, fn]],
                                 columns=col_names), ignore_index=True)

                # observations[f'threshold_{threshold}_class_{c}'] = {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}

        return df_obvs

    """
    def compute_multiclass_observations(self, class_id):
        gt_values = np.asarray(self.gt_values)

        col_names = ["th", "tp", "fp", "tn", "fn"]
        df_obvs = pd.DataFrame(columns=col_names)

        for threshold in self.thresholds:

            # Apply threshold to prediction probabilities and get class labels
            y_pred = (self.prob_values > threshold).argmax(axis=1)

            # Compute TP, FP, TN, FN for class c
            tp = np.sum((gt_values == class_id) & (y_pred == class_id))
            fp = np.sum((gt_values != class_id) & (y_pred == class_id))
            tn = np.sum((gt_values != class_id) & (y_pred != class_id))
            fn = np.sum((gt_values == class_id) & (y_pred != class_id))

            df_obvs = df_obvs.append(
                pd.DataFrame([[threshold, tp, fp, tn, fn]],
                             columns=col_names), ignore_index=True)
        return df_obvs
    """

    def compute_class_observations(self, class_id, th=0.5):
        tp = 0
        fp = 0
        tn = 0
        fn = 0

        for actual_value, pred_value, pred_prob, in zip(self.gt_values,
                                                        self.pred_values,
                                                        self.prob_values):
            # if actual_value == pred_value and class_id == actual_value:
            if actual_value == pred_value and class_id == actual_value and pred_prob >= th:
                tp += 1

            elif actual_value != class_id and pred_value == class_id or pred_prob < th:
                fp += 1

            elif actual_value == class_id and pred_value != actual_value and pred_prob >= th:
                fn += 1

            elif actual_value != class_id and pred_value == actual_value or pred_value != actual_value:
                    tn += 1

        return tp, fp, tn, fn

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

    def compute_tot_accuracy(self):
        return (self.tot_tp + self.tot_tn) / \
            (self.tot_tp + self.tot_tn + self.tot_fp + self.tot_fn)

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

        _, y_pred = probs.topk(1)

        if probs.requires_grad:
            return probs.detach().numpy, y_pred
        else:
            return probs.cpu().numpy(), y_pred
