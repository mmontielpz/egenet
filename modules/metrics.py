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
        print(f'[DEBUG] Targets (shape): {targets.shape}')
        print(f'[DEBUG] Targets (np values): {targets}')

        # Get model prediction
        pred = torch.softmax(logits, dim=1)

        # Convert the predicted probabilities tensor to a numpy array
        pred = pred.cpu().detach().numpy()
        print(f'[DEBUG] Model prediction (shape): {pred.shape}')
        print(f'[DEBUG] Model prediction (np values): {pred}')

        # Save gt and predictions
        self.gt += targets
        self.pred += pred

    def get_confusion_matrix(self):

        # Generate the confusion matrix
        return confusion_matrix(self.gt, self.pred)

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
