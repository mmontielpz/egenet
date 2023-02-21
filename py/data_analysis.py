'''
Script to get data analysis of Traffic Sign Dataset
'''

import pathmagic

import os
import logging
import argparse

import pandas as pd

from modules.utils import (
    _init_logger, get_path, count_samples
)

from modules.vis import (
    plot_config, plot_class_dist
)

# Ignore noqa pep8
assert pathmagic


def read_data(dataset_name):

    # Read dataset csv file
    dataset_path = get_path('data') + dataset_name + '/'

    # Create csv file name
    csv_dataset = dataset_path + "gt_dataset.csv"
    csv_train = dataset_path + "gt_train.csv"
    csv_valid = dataset_path + "gt_valid.csv"
    csv_test = dataset_path + "gt_test.csv"

    # Reading data as data frame
    df_dataset = pd.read_csv(csv_dataset, sep=";", engine="python")
    df_train = pd.read_csv(csv_train, sep=";", engine="python")
    df_valid = pd.read_csv(csv_valid, sep=";", engine="python")
    df_test = pd.read_csv(csv_test, sep=";", engine="python")

    data = {}
    data["dataset"] = df_dataset
    data["train"] = df_train
    data["valid"] = df_valid
    data["test"] = df_test

    return data


def get_data_info(data):

    # Get total classes and tot samples
    num_classes = len(data['label'].unique())
    num_samples = len(data.index)

    return num_classes, num_samples


def save_data_info(dataset_name, data):

    # Extracting data
    data_dataset = data["dataset"]
    data_train = data["train"]
    data_valid = data["valid"]
    data_test = data["test"]

    # Dataset info
    dataset_classes, dataset_samples = get_data_info(data_dataset)

    # Train info
    train_classes, train_samples = get_data_info(data_train)

    # Valid info
    valid_classes, valid_samples = get_data_info(data_valid)

    # Test info
    test_classes, test_samples = get_data_info(data_test)

    # Create data frame
    col_names = ['dataset_classes', 'dataset_samples',
                 'train_samples', 'valid_samples', 'test_samples']

    data_info = pd.DataFrame(columns=col_names)

    data_info = data_info.append(
        pd.DataFrame(
            [[dataset_classes, dataset_samples,
              train_samples, valid_samples, test_samples]],
            columns=col_names), ignore_index=True)

    # Getting samples by class for the dataset, validation and test sets
    dataset_samples = count_samples(dataset_name, data_dataset)
    train_samples = count_samples(dataset_name, data_train)
    valid_samples = count_samples(dataset_name, data_valid)
    test_samples = count_samples(dataset_name, data_test)

    # Convert all key-value pairs of dict to list of tuples
    dataset_samples = list(dataset_samples.items())
    dataset_samples = [list(e) for e in dataset_samples]

    train_samples = list(train_samples.items())
    train_samples = [list(e) for e in train_samples]

    valid_samples = list(valid_samples.items())
    valid_samples = [list(e) for e in valid_samples]

    test_samples = list(test_samples.items())
    test_samples = [list(e) for e in test_samples]

    # Create data frames
    col_names = ['class_id', 'samples']

    # Create dataframes
    dataset_info = pd.DataFrame(columns=col_names)
    train_info = pd.DataFrame(columns=col_names)
    valid_info = pd.DataFrame(columns=col_names)
    test_info = pd.DataFrame(columns=col_names)

    # Saving data to dataframe
    dataset_info = dataset_info.append(
        pd.DataFrame(dataset_samples, columns=col_names), ignore_index=True)

    train_info = train_info.append(
        pd.DataFrame(train_samples, columns=col_names), ignore_index=True)

    valid_info = valid_info.append(
        pd.DataFrame(valid_samples, columns=col_names), ignore_index=True)

    test_info = test_info.append(
        pd.DataFrame(test_samples, columns=col_names), ignore_index=True)

    # Write to csv files
    csv_file = get_path('results') + dataset_name + "_data_info.csv"
    data_info.to_csv(csv_file, index=False)

    csv_file = get_path('results') + dataset_name + "_dataset_info.csv"
    dataset_info.to_csv(csv_file, index=False)

    csv_file = get_path('results') + dataset_name + "_train_info.csv"
    train_info.to_csv(csv_file, index=False)

    csv_file = get_path('results') + dataset_name + "_valid_info.csv"
    valid_info.to_csv(csv_file, index=False)

    csv_file = get_path('results') + dataset_name + "_test_info.csv"
    test_info.to_csv(csv_file, index=False)


def data_analyst(args):

    # Read data
    dataset_name = args.dataset_name
    data = read_data(dataset_name)

    # Get and save data info
    save_data_info(dataset_name, data)

    # Get samples by class
    class_samples = count_samples(dataset_name, data["dataset"])

    # Plot classes distribution
    fig_name = get_path('results') + dataset_name + "_class_dist.png"

    # Setting plot configuration
    if dataset_name == 'lisaC':
        fig_size = [8, 18]

    elif dataset_name == 'gtsrb':
        fig_size = [8, 34]

    else:
        raise ValueError(f"The {dataset_name} datasetname doesn't exists")

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
        "text.usetex": True,
        "figure.figsize": fig_size,
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    plot_class_dist(dataset_name, class_samples, 0.75, fig_name)


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('data_analysis')
    _logger = logging.getLogger('data_analysis')
    _logger.info('Data analysis started')

    # Read data
    dataset_name = args.dataset_name
    data = read_data(dataset_name)
    _logger.info('Dataset readed')

    # Get and save data info
    save_data_info(dataset_name, data)

    # Get samples by class
    class_samples = count_samples(dataset_name, data["dataset"])
    _logger.info('Count samples by class')

    # Plot classes distribution
    fig_name = get_path('results') + dataset_name + "_class_dist.png"

    # Setting plot configuration
    if dataset_name == 'lisaC':
        fig_size = [8, 18]

    elif dataset_name == 'gtsrb':
        fig_size = [8, 34]

    else:
        raise ValueError(f"The {dataset_name} datasetname doesn't exists")

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
        "text.usetex": True,
        "figure.figsize": fig_size,
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    plot_class_dist(dataset_name, class_samples, 0.75, fig_name)
    _logger.info('Plotting class distribution')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')

    args = parser.parse_args()

    main(args)
