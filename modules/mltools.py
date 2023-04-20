import pathmagic

from config import map_class

import math
import time
import torch
import shutil
import random
import numpy as np
import pandas as pd

import torch.nn as nn
import torch.nn.functional as F
import torch.cuda as cuda
import torch.optim as optim
import albumentations as A

from os import path
from tqdm import tqdm

from torch.utils.data import DataLoader
from albumentations.pytorch import ToTensorV2
from balanced_loss import Loss

from modules.dataset import TSDataset
from modules.metrics import Metrics

from modules.utils import (
    get_path, get_major_minor_classes,
    count_samples, get_num_classes
)

from modules.aug import (
    add_shadow, add_darken, add_brighten,
    add_snow, add_rain
)

assert pathmagic


class Transforms:
    def __init__(self, img_size):

        ops = [A.Resize(img_size, img_size),
               A.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225],)]

        ops.append(ToTensorV2())

        # if augs:
        #     augs = [

        self.transforms = A.Compose(ops)

    def __call__(self, image, *args, **kwags):
        return self.transforms(image=np.array(image))


def compute_throughput(model, dataloader):
    """
    Measures training throughput in samples per second (sps).

    Args:
        model (torch.nn.Module): PyTorch model.
        dataloader (torch.utils.data.DataLoader): PyTorch DataLoader for training data.

    Returns:
        float: Training throughput in samples per second (sps).
    """

    # Switch to evaluation mode to disable dropout, etc.
    model.eval()
    model.to("cuda")

    num_samples = 0
    start_time = time.time()

    loop = tqdm(dataloader, leave=True, desc="Measuring Training Throughput")

    with torch.no_grad():

        for batch_idx, (inputs, targets) in enumerate(loop):
            inputs, targets = inputs.to("cuda"), targets.to("cuda")
            _ = model(inputs)
            num_samples += len(inputs)

    end_time = time.time()
    total_time = end_time - start_time
    throughput = num_samples / total_time

    return throughput


def get_sample(data, idx, show=True):

    # Extract data
    x, y = data[idx]

    if show:
        x = inv_norm(x)
        x = torch.permute(x, (1, 2, 0))
        x = np.array(x)

    return x, y


# TODO: Filter by class name (is more faster and easier)
def get_random_samples(dataset_name, data, n_samples):

    # Validate n samples >= dataset num classes
    dataset_num_classes = get_num_classes(dataset_name)

    if n_samples > dataset_num_classes:
        raise ValueError(f'num of unique samples {n_samples} > dataset num classes {dataset_num_classes}')

    # Create the original possible idxs for a dataset
    dataset_idxs = list(range(len(data)))

    # Get random list of idxs
    random_idxs = random.sample(range(0, len(data)-1), n_samples)

    # Remove random list of idxs from original list
    dataset_idxs = [idx for idx in dataset_idxs if idx not in random_idxs]

    rand_samples = []
    plotted_classes = []

    for idx in random_idxs:

        # Get sample
        x, y = get_sample(data, idx)

        # Check if y label is similar to the other ones
        while y in plotted_classes:

            # Get random idx
            rand_idx = random.choice(dataset_idxs)

            # Remove the idx
            dataset_idxs.remove(rand_idx)

            # Getting a sample
            x, y = get_sample(data, rand_idx)

        # Getting y item
        y = y.item()

        # Add y to plotted class
        plotted_classes.append(y)

        # Map class label
        y = map_class(dataset_name, "id", y)

        # Create new sample
        sample = (x, y)

        # Add new sample
        rand_samples.append(sample)

    return rand_samples


def get_specific_sample(dataset_name, class_name, data):

    # Map class by name
    class_id = map_class(dataset_name, "name", class_name)

    # Search sample
    idx = 0

    label = class_id + 1
    while class_id != label:

        # Get one sample from data
        img, label = get_sample(data, idx)
        print(f"Search for class {class_name} with id {class_id}, and found {label}")

        # Next sample
        idx += 1

    return img, label


def topk_samples(cfg, topk=5):

    # Getting dataset path
    data_path = get_path("data")
    dataset_path = data_path + cfg.DATASET.NAME + "/"
    csv_file = dataset_path + "gt_test.csv"

    # Reading csv file
    df_dataset = pd.read_csv(csv_file, sep=";", engine="python")

    # Getting samples by class
    class_samples = count_samples(cfg.DATASET.NAME, df_dataset)

    # Getting topk samples
    minor_samples, major_samples = get_major_minor_classes(class_samples,
                                                           topk)

    return minor_samples, major_samples


def inv_norm(tensor):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def crop_img(img, x1, x2, y1, y2):
    return img[y1:y2, x1:x2]


def save_ckp(state, is_best, ckp_path, best_model_path):
    """
    Save the state of the model into a checkpoint file
    Args:
        state: the checkpoint we want to save.
        is_best: is this the best checkpoint; min validation loss.
        ckp_path: path to save checkpoint.
        best_model_path: path to save best model
    """

    # If is a best model
    if is_best:

        # Validate if the checkpoint file exists
        if path.exists(ckp_path):

            # Copy that checkpoint file to best path given
            shutil.copy(ckp_path, best_model_path)

        else:
            # Save checkpoint data to the path given
            torch.save(state, best_model_path)
    else:
        # Save checkpoint data to the path given
        torch.save(state, ckp_path)


def load_dataset(cfg):

    # Getting data workspace
    data_path = get_path('data')

    if cfg.DATASET.NAME.lower() == 'gtsrb':
        data_path += "gtsrb/"

    elif cfg.DATASET.NAME.lower() == 'lisac':
        data_path += "lisaC/"

    elif cfg.DATASET.NAME.lower() == 'lisad':
        data_path += "lisaD/"

    else:
        raise ValueError(f"The dataset {cfg.DATASET.NAME} doesn't exists")

    # Read GT Train, Valid, Test
    csv_train = data_path + "gt_train.csv"
    csv_valid = data_path + "gt_valid.csv"
    csv_test = data_path + "gt_test.csv"

    df_train = pd.read_csv(csv_train, sep=";", engine="python")
    df_valid = pd.read_csv(csv_valid, sep=";", engine="python")
    df_test = pd.read_csv(csv_test, sep=";", engine="python")

    # Create Data transformation
    transform = Transforms(img_size=cfg.DATASET.IMAGE_SIZE)

    # Create Train Dataset
    train_dataset = TSDataset(dataset_name=cfg.DATASET.NAME.lower(),
                              annotations=df_train,
                              root_path=data_path,
                              transform=transform)

    # Create Valid Dataset
    valid_dataset = TSDataset(dataset_name=cfg.DATASET.NAME.lower(),
                              annotations=df_valid,
                              root_path=data_path,
                              transform=transform)

    # Create Test Dataset
    test_dataset = TSDataset(dataset_name=cfg.DATASET.NAME.lower(),
                             annotations=df_test,
                             root_path=data_path,
                             transform=transform)

    dataset = {}
    dataset["train"] = train_dataset
    dataset["valid"] = valid_dataset
    dataset["test"] = test_dataset

    return dataset


def load_dataloaders(dataset, cfg):

    train_dataloader = DataLoader(
        dataset=dataset["train"],
        batch_size=cfg.DATASET.BATCH_SIZE,
        num_workers=cfg.DATASET.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    valid_dataloader = DataLoader(
        dataset=dataset["valid"],
        batch_size=cfg.DATASET.BATCH_SIZE,
        num_workers=cfg.DATASET.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    test_dataloader = DataLoader(
        dataset=dataset["test"],
        batch_size=cfg.DATASET.BATCH_SIZE,
        num_workers=cfg.DATASET.NUM_WORKERS,
        drop_last=False,
        shuffle=True,
    )

    dataloaders = {}
    dataloaders["train"] = train_dataloader
    dataloaders["valid"] = valid_dataloader
    dataloaders["test"] = test_dataloader

    return dataloaders


def load_ckp(ckp_cfg, mode):

    # getting all stuff
    model_ckp = ckp_cfg["model_ckp"]
    model = ckp_cfg["model"]

    # Train mode
    if mode:

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = True

        # Loading model checkpoint
        model_ckp = torch.load(model_ckp, map_location="cpu")

        # Loading class to idx
        model.class_id_to_name = model_ckp['class_id_to_name']

        # Getting state model dict
        weights_model = model_ckp["model_state_dict"]
        model.load_state_dict(weights_model)
        model.train()

        # Getting optimizer state
        optimizer = ckp_cfg["optimizer"]
        optimizer.load_state_dict(model_ckp["optimizer_state_dict"])

        # Getting loss function
        loss_fn = model_ckp["loss_fn"]

        return model, optimizer, loss_fn

    else:

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        # Loading model checkpoint
        model_ckp = torch.load(model_ckp, map_location="cpu")

        # Loading class to idx
        model.class_id_to_name = model_ckp['class_id_to_name']

        # Getting state model dict
        weights_model = model_ckp["model_state_dict"]
        model.load_state_dict(weights_model)
        model.eval()

        return model


def build_loss(cfg):

    if cfg.SOLVER.LOSS_FN.lower() == 'cross':
        loss_fn = nn.CrossEntropyLoss()
    elif cfg.SOLVER.LOSS_FN.lower() == 'focal':
        loss_fn = Loss(
            loss_type="focal_loss",
            beta=0.999,
            fl_gamma=2,
            samples_per_class=cfg.DATASET.SAMPLES_PER_CLASS,
            class_balanced=False,
        )
        # loss_fn = FocalLoss()
    else:
        raise ValueError(f"{cfg.SOLVER.LOSS_FN.lower()} don't found")

    return loss_fn


def build_optimizer(cfg, model):

    if cfg.SOLVER.OPTIMIZER.lower() == 'adam':
        optimizer = optim.Adam(model.parameters())
    else:
        raise ValueError(f"{cfg.SOLVER.OPTIMIZER} don't found")

    return optimizer


def model_prediction(model_output, topk=1):

    # Create Softmax
    sm = nn.Softmax(dim=0)

    # Get top prediction of output model
    probs = sm(model_output)
    y_prob, y_pred = probs.topk(topk, dim=1)

    return y_prob, y_pred


def compute_topn_accuracy(model, dataloader, k=5):
    # Check orig function
    # https://discuss.pytorch.org/t/top-k-error-calculation/48815/2

    loop = tqdm(dataloader, leave=True)

    correct = 0
    total = 0

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(loop):

            # Send images to device
            images, labels = images.to("cuda"), labels.to("cuda")

            # Forward pass
            outputs = model(images)

            # Model prediction
            _, predicted = model_prediction(outputs, k)
            predicted = predicted.t()

            # Reshape targets
            labels = labels.view(1, -1).expand_as(predicted)

            # Flatten predicted tensor and compare with true labels
            correct += (predicted == labels).sum().item()
            total += images.size(0)

    # Compute top-N accuracy
    accuracy = 100 * correct / total
    accuracy = round(accuracy, 2)

    return accuracy


def compute_class_predictions(class_names, output, y_target):

    # We need two lists to keep track of class-wise accuracy.
    class_correct = list(0. for i in range(len(class_names)))
    class_samples = list(0. for i in range(len(class_names)))

    # Create Softmax
    sm = torch.nn.Softmax(dim=0)
    # _, y_pred = torch.max(y_pred.data, 1)
    # correct = (y_pred == y_target).squeeze()

    # Iterate each sample of batch
    for i in range(len(output)):

        # Get ground truth target
        label = y_target[i]

        # Get top prediction
        probs = sm(output[i])
        _, y_pred = probs.topk(1)

        # Check if y pred == y target
        correct = (y_pred == label)
        correct = correct.item()

        # True prediction
        if correct:
            class_correct[label] += 1
        else:
            class_correct[label] += 0

        class_samples[label] += 1

    return class_correct, class_samples


def compute_batch_accuracy(num_classes, class_preds, class_samples):

    batch_acc = list(0. for i in range(num_classes))

    # Calculate the accuracy for each class
    for i in range(len(class_samples)):

        if class_samples[i] != 0:
            batch_acc[i] += class_preds[i] / class_samples[i]

        else:
            batch_acc[i] += class_preds[i]

    return batch_acc


def calculate_accuracy(y_pred, y_target):
    top_pred = y_pred.argmax(1, keepdim=True)
    correct = top_pred.eq(y_target.view_as(top_pred)).sum()
    acc = correct.float() / y_target.shape[0]

    return acc


def one_epoch(params, mode):

    num_classes = params["num_classes"]
    dataloader = params["dataloader"]
    model = params["model"]
    device = params["device"]
    loss_fn = params["loss_fn"]
    optimizer = params["optimizer"]

    loop = tqdm(dataloader, leave=True)

    batch_loss = 0.0
    epoch_loss = 0.0

    # Get classes names
    class_names = list(model.class_id_to_name.values())
    # class_num = len(class_names)

    # Metrics lists
    class_f1scores = []
    class_precs = []
    class_recs = []

    # Create Metrics object
    metrics = Metrics(class_names)

    # Train
    if mode:

        # Setting train mode
        model.train()

        for batch_idx, (x, y) in enumerate(loop):

            # Clean gradient
            optimizer.zero_grad()

            # Send data to cuda
            x, y = x.to(device), y.to(device)

            # Prediction
            y_pred = model(x)

            # New Focal Loss
            loss = loss_fn(y_pred, y)

            # Casting to avoid NaN
            loss = loss.double()

            # Backward
            loss.backward()
            optimizer.step()

            # Add batch samples to metrics object
            metrics.add_samples(y_pred, y)

            # Getting batch loss
            batch_loss += loss.item() * x.size(0)

        # Get metrics object predictions
        metrics.get_cm_cases()

        # Computing precision, recall, and f1-score per class
        for i in range(num_classes):

            # Compute class metrics
            class_prec = round(metrics.compute_class_prec(i), 4)
            class_rec = round(metrics.compute_class_rec(i), 4)
            class_f1score = round(metrics.compute_class_f1score(i), 4)

            # Append class metrics
            class_precs.append(class_prec)
            class_recs.append(class_rec)
            class_f1scores.append(class_f1score)

        # Calculate epoch loss
        epoch_loss = batch_loss / len(dataloader.dataset)

        # Getting macro prec
        epoch_macro_prec = np.array(class_precs)
        epoch_macro_prec = np.mean(epoch_macro_prec)
        epoch_macro_prec = round(epoch_macro_prec, 4)

        # Getting macro rec
        epoch_macro_rec = np.array(class_recs)
        epoch_macro_rec = np.mean(epoch_macro_rec)
        epoch_macro_rec = round(epoch_macro_rec, 4)

        # Get macro f1-score
        epoch_macro_f1score = np.array(class_f1scores)
        epoch_macro_f1score = np.mean(epoch_macro_f1score)
        epoch_macro_f1score = round(epoch_macro_f1score, 4)

        epoch_metrics = {}
        epoch_metrics["loss"] = epoch_loss
        epoch_metrics["prec"] = epoch_macro_prec
        epoch_metrics["rec"] = epoch_macro_rec
        epoch_metrics["f1score"] = epoch_macro_f1score

        return model, epoch_metrics

    else:

        # Setting evaluation mode
        model.eval()

        for batch_idx, (x, y) in enumerate(loop):

            # Send data to cuda
            x, y = x.to(device), y.to(device)

            with torch.no_grad():

                # Prediction
                y_pred = model(x)

                # New Focal Loss
                loss = loss_fn(y_pred, y)

                # Casting to avoid NaN
                loss = loss.double()

                # Add batch samples to metrics object
                metrics.add_samples(y_pred, y)

                # Getting batch loss
                batch_loss += loss.item() * x.size(0)

        # Get metrics object predictions
        metrics.get_cm_cases()

        # Computing precision, recall, and f1-score per class
        print('\n')
        for i in range(num_classes):

            # Compute class metrics
            class_prec = round(metrics.compute_class_prec(i), 4)
            class_rec = round(metrics.compute_class_rec(i), 4)
            class_f1score = round(metrics.compute_class_f1score(i), 4)
            print(f"F1-Score of class {class_names[i]}: {class_f1score}")

            # Append class metrics
            class_precs.append(class_prec)
            class_recs.append(class_rec)
            class_f1scores.append(class_f1score)
        print('\n')

        # Calculate epoch loss
        epoch_loss = batch_loss / len(dataloader.dataset)

        # Getting macro prec
        epoch_macro_prec = np.array(class_precs)
        epoch_macro_prec = np.mean(epoch_macro_prec)
        epoch_macro_prec = round(epoch_macro_prec, 4)

        # Getting macro rec
        epoch_macro_rec = np.array(class_recs)
        epoch_macro_rec = np.mean(epoch_macro_rec)
        epoch_macro_rec = round(epoch_macro_rec, 4)

        # Get macro f1-score
        epoch_macro_f1score = np.array(class_f1scores)
        epoch_macro_f1score = np.mean(epoch_macro_f1score)
        epoch_macro_f1score = round(epoch_macro_f1score, 4)

        epoch_metrics = {}
        epoch_metrics["metrics"] = metrics
        epoch_metrics["loss"] = epoch_loss
        epoch_metrics["prec"] = epoch_macro_prec
        epoch_metrics["rec"] = epoch_macro_rec
        epoch_metrics["f1score"] = epoch_macro_f1score

        return epoch_metrics


def training(params):

    # Getting model path
    model_path = params["model_path"]

    cols = ['epoch', 'epoch time', 'step execution time', 'throughput',
            'train loss', 'valid loss']

    df = pd.DataFrame(columns=cols)

    # Getting dataset name
    dataset_name = params["dataset_name"]
    model_name = params["model_name"]

    # Create csv file
    csv_name = dataset_name + model_name + "-global-losses.csv"
    csv_file = model_path + csv_name

    # Write csv file
    df.to_csv(csv_file, index=False)

    model = params["model"]
    num_epochs = params["num_epochs"]

    dataloaders = params["dataloaders"]
    train_loader = dataloaders["train"]
    valid_loader = dataloaders["valid"]

    # Create list metrics
    train_losses = []
    valid_losses = []

    train_f1scores = []
    valid_f1scores = []

    early_stopping_iter = 20
    early_stopping_counter = 0

    valid_loss = 0.0
    best_valid_loss = np.inf

    # Getting the total samples of the train data loader
    tot_samples = len(train_loader.dataset)

    # Getting total steps
    steps = len(train_loader)

    # Training and evaluation model
    for epoch in range(num_epochs):

        epoch += 1

        # Create CUDA Events to estimate training time
        start_train = cuda.Event(enable_timing=True)
        end_train = cuda.Event(enable_timing=True)

        # Getting train losses
        params["dataloader"] = train_loader

        # Start training
        model.train()
        start_train.record()
        model, epoch_metrics = one_epoch(params, True)
        end_train.record()

        # Waits for everything to finish running
        cuda.synchronize()

        # Extracting train epoch metrics
        train_loss = epoch_metrics["loss"]
        train_f1score = epoch_metrics["f1score"]

        # Calculate total time per epoch
        epoch_time = start_train.elapsed_time(end_train)

        # Calculate total time per epoch
        step_time = epoch_time / steps

        # Calculate the training throughput
        throughput = tot_samples / epoch_time

        # Rounding with four precision
        epoch_time = round(epoch_time, 4)
        step_time = round(step_time, 4)
        throughput = round(throughput, 4)

        # Getting valid losses
        model.eval()
        params["dataloader"] = valid_loader
        epoch_metrics = one_epoch(params, False)

        # Extracting valid epoch metrics
        valid_loss = epoch_metrics["loss"]
        valid_f1score = epoch_metrics["f1score"]
        valid_rec = epoch_metrics["rec"]
        valid_prec = epoch_metrics["prec"]

        # Adding losses
        train_losses.append(train_loss)
        train_f1scores.append(train_f1score)

        valid_losses.append(valid_loss)
        valid_f1scores.append(valid_f1score)

        # Create checkpoint
        checkpoint = {
            'state_dict': model.state_dict(),
        }

        # Set checkpoint name
        ckp_model = model_path + "cpk-epoch-" + str(epoch) + ".pt"
        best_model = model_path + "best-model.pt"

        # Save the model for the best validation loss
        if valid_loss < best_valid_loss:
            print('[+] Saving new best model')

            # Save checkpoint as best model
            save_ckp(checkpoint, True, ckp_model, best_model)

            # Update best valid loss
            best_valid_loss = valid_loss

        else:
            early_stopping_counter += 1

        # Check early stopping
        if early_stopping_counter > early_stopping_iter \
                or math.isnan(valid_loss) or math.isinf(valid_loss) \
                or math.isnan(train_loss) \
                or math.isinf(train_loss):
            print(f'[INFO] Early stopping at epoch {epoch}')
            break
        else:
            pass

        # Create new df and add data
        df = pd.DataFrame([[epoch, epoch_time, step_time, throughput,
                            train_loss, valid_loss]],
                          columns=cols)

        # Write to csv file
        df.to_csv(csv_file, mode='a', header=False, index=False)

        print(f'|Epoch {epoch} | Valid loss {math.ceil(valid_loss * 10000) / 10000} | Macro F1-Score: {valid_f1score}\n')
        print(f'[INFO] Training throughput: {throughput} samples/s')
        print(f'[INFO] Early stopping counter {early_stopping_counter}')

    dict_losses = {}
    dict_losses["train_losses"] = train_losses
    dict_losses["train_f1scores"] = train_f1scores
    dict_losses["valid_losses"] = valid_losses
    dict_losses["valid_f1scores"] = valid_f1scores

    # Saving valid results
    dict_losses["valid_macro_f1score"] = valid_f1score
    dict_losses["valid_macro_rec"] = valid_rec
    dict_losses["valid_macro_prec"] = valid_prec

    return dict_losses


def testing(params):

    dataloaders = params["dataloaders"]
    params["dataloader"] = dataloaders["test"]

    # Getting epoch metrics
    epoch_metrics = one_epoch(params, False)

    # Extract epoch metrics
    loss = epoch_metrics["loss"]
    f1score = epoch_metrics["f1score"]

    print(f'| Test Loss {math.ceil(loss * 10000) / 10000}| Macro F1-Score {f1score}\n')

    return epoch_metrics


def model_probs(model_outputs):

    # Get probabilities
    probs = F.softmax(model_outputs, dim=0)

    return probs


def predict(img, model, topk=5):

    # Set model on eval mode
    model.eval()

    # Unsqueeze to create 4D tensor (add batch size = 1)
    img = img.unsqueeze(0)

    # Send data and model to device
    img = img.to("cuda")
    model = model.to("cuda")

    # Get probabilities
    sm = torch.nn.Softmax(dim=1)
    pred = model.forward(img)
    probs = sm(pred)

    # Get top K probabilities
    top_probs, top_labels = probs.topk(topk)

    # Get top labels
    top_labels = list(top_labels[0].cpu().numpy())

    # Get top classes
    top_classes = [model.class_id_to_name[label] for label in top_labels]

    return top_probs, top_labels, top_classes


def compute_observation(obs, class_id, gt, pred, prob, th):

    if prob >= th:

        if gt == pred and class_id == gt:
            obs["tp"] += 1

        elif gt != class_id and pred == class_id:
            obs["fp"] += 1

        else:

            if gt == class_id and pred != gt:
                obs["fn"] += 1

            elif gt != class_id and pred == gt or pred != gt:
                obs["tn"] += 1

    return obs


def compute_class_observations(class_id, gt, preds,
                               prob_preds, threshold, debug=False):

    if debug:

        col_names = ["class id", "gt", "pred", "prob", "th",
                     "tp", "fp", "tn", "fn"]

        df_metrics = pd.DataFrame(columns=col_names)

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for actual_value, pred_value, pred_prob, in zip(gt, preds, prob_preds):

        if pred_prob >= threshold:

            if actual_value == pred_value and class_id == actual_value:
                tp += 1

            elif actual_value != class_id and pred_value == class_id:
                fp += 1
        else:

            if actual_value == class_id and pred_value != actual_value:
                fn += 1

            elif actual_value != class_id and pred_value == actual_value or pred_value != actual_value:
                tn += 1

        if debug:

            # Append data metrics
            df_metrics = df_metrics.append(
                pd.DataFrame([[class_id, actual_value, pred_value, pred_prob,
                               threshold, tp, fp, tn, fn]],
                             columns=col_names), ignore_index=True)

    if debug:
        return tp, fp, tn, fn, df_metrics
    else:
        return tp, fp, tn, fn


def compute_tpr(tp, fn):
    if tp == 0 and fn == 0:
        return 0

    tpr = tp / (tp + fn)
    tpr = round(tpr, 4)

    if math.isnan(tpr):
        return 0

    return tpr


def compute_fpr(fp, tn):
    if fp == 0 and tn == 0:
        return 0

    fpr = fp / (fp + tn)
    fpr = round(fpr, 4)

    if math.isnan(fpr):
        return 0

    return fpr


def compute_class_roc(dataset_name, class_id, gt, preds,
                      probs_preds, thresholds, debug=False):

    if debug:

        # Getting class name
        class_name = map_class(dataset_name, "id", class_id)

        col_names = ["class", "threshold",
                     "tp", "fp", "tn", "fn", "tpr", "fpr"]

        df_metrics = pd.DataFrame(columns=col_names)

    roc_points = []

    for th in thresholds:

        # Computing Observations
        tp, fp, tn, fn, debug_metrics = compute_class_observations(class_id,
                                                                   gt, preds,
                                                                   probs_preds,
                                                                   th, True)
        # Computing TPRs and FPRs
        tpr = compute_tpr(tp, fn)
        fpr = compute_fpr(fp, tn)

        if debug:
            # Append data metrics
            df_metrics = df_metrics.append(
                pd.DataFrame([[class_name, th, tp, fp, tn, fn, tpr, fpr]],
                             columns=col_names), ignore_index=True)

        roc_points.append([fpr, tpr])

    if debug:
        print()
        print("[DEBUG] Observations")
        print(debug_metrics)
        print()

    # Computing auc
    auc = compute_auc(roc_points)

    # Adding sentinel points
    roc_points.insert(0, [0, 0])
    roc_points.append([1, 1])
    # print(roc_points)

    if debug:
        return roc_points, auc, df_metrics
    else:
        return roc_points, auc


def compute_auc(roc_points):

    fprs = []
    tprs = []

    for i in range(len(roc_points)-1):
        point1 = roc_points[i]
        point2 = roc_points[i+1]

        tprs.append([point1[0], point2[0]])
        fprs.append([point1[1], point2[1]])

    # We use Trapezoidal rule to calculate the area under the curve and
    # approximating the integral
    auc = sum(np.trapz(tprs, fprs)) + 1

    return auc


def add_noise(img, type_noise):

    # Adding shadow noise
    if type_noise.lower() == "shadow":
        n_shadows = 8
        img = add_shadow(img, n_shadows)

    elif type_noise.lower() == "dark":
        img = add_darken(img)

    elif type_noise.lower() == "bright":
        img = add_brighten(img)

    elif type_noise.lower() == "snow":
        img = add_snow(img)

    elif type_noise.lower() == "rain":
        img = add_rain(img)

    else:
        raise ValueError(f"{type_noise} doesn't exists")

    # Cast to float32
    img = img.astype(np.float32)

    # Validate min and max values of im
    if img.max() > 1.0:
        img[img > 1.0] = 1.0

    elif img.min() < 0.0:
        img[img < 0.0] = 0.0

    return img
