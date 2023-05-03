import pathmagic

import os
import sys
import torch
import shutil
import pathlib
import logging
import pickle
import numpy as np
import pandas as pd

import torch.nn as nn

from typing import Optional
from sklearn.model_selection import train_test_split

assert pathmagic


def compute_avg(list_values):

    # Convert list to np array
    np_array = np.array(list_values)

    # Compute avg
    return float(np.mean(np_array))


def get_samples_per_class(dataset_name, train=True):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name} doesn't found")

    # Read data
    dataset_path = "/workspace/nca2022/data/" + dataset_name + "/"

    if train:
        mode = "train"
    else:
        mode = "test"

    csv_dataset = dataset_path + "gt_" + mode + ".csv"
    data = pd.read_csv(csv_dataset, sep=";", engine="python")

    # Get samples by class id
    min_class_id = data["label"].min()
    max_class_id = data["label"].max()

    # Count samples by class
    classes = []
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data.loc[data["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

        # Get the numb of samples
        classes.append(len(class_samples))

    return classes






def make_directory(path):
    try:
        os.mkdir(path)
        return True
    except Exception:
        return False


def copy_data(source_data, destination_data):
    try:
        shutil.copy(source_data, destination_data)
        print(f"File {destination_data} copied successfully.")

    # If source and destination are same
    except shutil.SameFileError:
        print("Source and destination represents the same file.")

    # If there is any permission issue
    except PermissionError:
        print("Permission denied.")

    # For other errors
    except:
        print("Error occurred while copying file.")


def pkl(file, objects, mode=False):
    data = None

    if mode:
        # Open pickle file write bytes
        pickle_file = open(file, "wb")

        # Dumping pickle file
        pickle.dump(objects, pickle_file)

    else:
        # Open pickle file read bytes
        pickle_file = open(file, "rb")

        # Load pickle data
        data = pickle.load(pickle_file)

    # Close pickle file
    pickle_file.close()

    return data


def get_path(path_name):
    workspace_path = pathlib.Path().absolute()
    workspace_path = workspace_path.parent
    workspace_path = str(workspace_path)
    workspace_path = workspace_path + '/' + path_name + '/'
    return workspace_path


def get_num_classes(dataset_name):

    if dataset_name.lower() == 'gtsrb':
        num_classes = 43

    elif dataset_name.lower() == 'lisac' or dataset_name.lower() == 'lisad':
        # num_classes = 35
        num_classes = 15
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def _init_logger(logger_name):
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
           '%(asctime)-15s:%(levelname)s:%(module)s.py:%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def set_model_cfg(new_cfg, model_cfg):

    # Set model configuration
    model_cfg.INIT_EXP_RATIO = new_cfg["init_exp_ratio"]
    model_cfg.EXP_RATIO = new_cfg["exp_ratio"]
    model_cfg.MAX_FEATURES = new_cfg["max_fts"]
    model_cfg.MIN_FEATURES_RATIO = new_cfg["min_fts_ratio"]

    return model_cfg


def count_samples(dataset_name, data_frame):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name} doesn't found")

    # Get samples by class id
    min_class_id = data_frame["label"].min()
    max_class_id = data_frame["label"].max()

    classes = {}

    # Count samples by class
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data_frame.loc[data_frame["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

        # Get the numb of samples
        classes[class_id] = len(class_samples)

    return classes


def get_major_minor_classes(class_samples, num_samples):

    # Order dictionary ascending way
    class_samples = {k: v for k, v in sorted(class_samples.items(), key=lambda item: item[1])}

    minor_classes = {k: class_samples[k] for k in list(class_samples)[:num_samples]}

    major_classes = {k: class_samples[k] for k in list(class_samples)[-num_samples:]}

    return minor_classes, major_classes


def split_data(dataset_name, df, test_size):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name.lower()} doesn't found")

    # Get class list based from specific dataset
    num_classes = get_num_classes(dataset_name)

    # Create list
    class_list = [class_id for class_id in range(0, num_classes)]

    # For each class
    train_list = []
    test_list = []

    for sign_class in class_list:

        # Extract specific class
        df_class = df.loc[df['label'] == sign_class]

        # Getting the number of samples
        class_samples = len(df_class.index)

        if class_samples > 1:

            # Splitting data
            train_split, test_split = train_test_split(df_class,
                                                       test_size=test_size,
                                                       shuffle=True)
            # Adding to splits list
            train_list.append(train_split)
            test_list.append(test_split)

        else:
            train_list.append(df_class)

    # Merge train and test sets
    train_set = pd.concat(train_list)
    test_set = pd.concat(test_list)

    print("[+] Splitting data into train and test sets")

    return train_set, test_set


def inv_norm(tensor):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def check_img(img):

    if torch.is_tensor(img):
        img = inv_norm(img)
        img = torch.permute(img, (1, 2, 0))
        img = np.array(img)

    else:
        raise ValueError("The image type is not a Torch Tensor!")

    return img


def torch_one_hot(target: torch.Tensor,
                  num_classes: Optional[int] = None) -> torch.Tensor:
    """
    Compute one hot encoding of input tensor
    Args:
        target: tensor to be converted
        num_classes: number of classes. If :attr:`num_classes` is None,
            the maximum of target is used
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if num_classes is None:
        num_classes = int(target.max().detach().item() + 1)
    dtype, device = target.dtype, target.device
    target_onehot = torch.zeros(*target.shape, num_classes, dtype=dtype, device=device)
    return target_onehot.scatter_(1, target.unsqueeze_(1), 1.0)


def one_hot_batch(target: torch.Tensor,
                  num_classes: Optional[int] = None,
                  dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    Compute one hot for input tensor (assumed to a be batch and thus saved
    into first dimension -> input should only have one channel)
    Args:
        target: long tensor to be converted
        num_classes: number of classes.
            If :attr:`num_classes` is None, the maximum of target is used
        dtype: optionally changes the dtype of the onehot encoding
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if target.dtype != torch.long:
        raise TypeError(f"Target tensor needs to be of type torch.long, found {target.dtype}")

    if target.ndim in [0, 1]:
        return torch_one_hot(target, num_classes)
    else:
        if num_classes is None:
            num_classes = int(target.max().detach().item() + 1)
        _dtype, device, shape = target.dtype, target.device, target.shape
        if dtype is None:
            dtype = _dtype
        target_onehot = torch.zeros(shape[0], num_classes, *shape[2:], dtype=dtype, device=device)
        return target_onehot.scatter_(1, target, 1.0)


def add_newline(string):

    long_string = len(string)

    if long_string >= 11:

        # Get last 11th char
        char = string[10]
        string_pos = 10

        while char != " " and string_pos+1 < long_string:

            # Get next position
            string_pos += 1

            # Get next char
            char = string[string_pos]

        return string[:string_pos] + "\n" + string[string_pos+1:]

    else:
        return string


def get_children(model: torch.nn.Module):

    # get children from model
    children = list(model.children())
    flatt_children = []

    if not children:
        # if model has no children; model is last child! :O
        return model
    else:
        # look for children from children... to the last child!
        for child in children:
            try:
                flatt_children.extend(get_children(child))
            except TypeError:
                flatt_children.append(get_children(child))
    return flatt_children


def get_type_op(op):

    if isinstance(op, nn.Conv2d):
        type_op = 'conv2d'
    elif isinstance(op, nn.ReLU):
        type_op = 'relu'
    elif isinstance(op, nn.LeakyReLU):
        type_op = 'leaky'
    elif isinstance(op, nn.Hardswish):
        type_op = 'hardswish'
    elif isinstance(op, nn.Hardsigmoid):
        type_op = 'hardsigmoid'
    elif isinstance(op, nn.MaxPool2d):
        type_op = 'maxpool2d'
    elif isinstance(op, nn.AvgPool2d):
        type_op = 'avgpool2d'
    elif isinstance(op, nn.AdaptiveAvgPool2d):
        type_op = 'adaptiveavgpool2d'
    elif isinstance(op, nn.BatchNorm2d):
        type_op = 'batchnorm2d'
    elif isinstance(op, nn.Linear):
        type_op = 'linear'
    elif isinstance(op, nn.Dropout):
        type_op = 'dropout'
    else:
        raise ValueError(f"{op.__class__.__name__} doesn't found")

    return type_op


def unique_ops(ops):
    unique = []

    for op in ops:

        # Get type of operation
        type_op = get_type_op(op)

        if not unique:
            unique.append(type_op)

        if type_op not in unique:
            unique.append(type_op)

    return unique


def valid_all_ops(model):

    # Get children modules of model (operations)
    ops = get_children(model)

    # Validate unique ops
    return unique_ops(ops)
