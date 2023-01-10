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

    # Reading data as data frame
    data = pd.read_csv(csv_dataset, sep=";", engine="python")

    return data


def get_data_info(csv_file, data):

    # Get total classes and tot samples
    num_classes = len(data['label'].unique())
    num_samples = len(data.index)

    # Create data frame
    col_names = ['classes', 'samples']
    data_info = pd.DataFrame(columns=col_names)

    data_info = data_info.append(pd.DataFrame(
        [[num_classes, num_samples]], columns=col_names), ignore_index=True)

    # Write to csv file
    data_info.to_csv(csv_file, index=False)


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

    # Get data info
    csv_file = get_path('results') + dataset_name + "_data_info.csv"
    get_data_info(csv_file, data)

    # Get samples by class
    class_samples = count_samples(dataset_name, data)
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

    plot_class_dist(fig_name, dataset_name, class_samples, 0.75)
    _logger.info('Plotting class distribution')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')
    parser.add_argument('--dataset_task', type=str, default='C',
                        help='Specify dataset type')

    args = parser.parse_args()

    main(args)
