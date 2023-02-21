'''
Script to make an experiment for specific Traffic Sign Dataset
'''

import pathmagic

import os
import logging
import argparse

from modules.utils import _init_logger
from train import train_model
from test import test_model
from eval import evaluation


# Ignore noqa pep8
assert pathmagic


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('experiment')
    _logger = logging.getLogger('experiment')
    _logger.info('Experiment started')

    # Training
    train_model(args, _logger)

    # Testing
    test_model(args, _logger)

    # Get evaluation
    evaluation(args, _logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default='lisaC',
                        help='Specify dataset name')
    parser.add_argument('--num_epochs', type=int, default=5,
                        help='Set the number of epochs')

    args = parser.parse_args()

    main(args)
