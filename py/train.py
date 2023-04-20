'''
Script to train model for Traffic Sign Dataset
'''

import pathmagic

import os
import gc
import logging
import argparse

import torch
import torch.cuda as cuda

from config import (
    cfg, map_gtsrb_class_by_id, map_lisa_class_by_id
)

from modules.model import build_model

from modules.utils import (
    pkl, _init_logger, get_path, get_num_classes,
    get_samples_per_class
)

from modules.mltools import (
    load_dataset, load_dataloaders, build_loss, build_optimizer, training
)


# Ignore noqa pep8
assert pathmagic


def train(cfg, logger):

    # Loading dataset
    dataset = load_dataset(cfg)

    # Loading dataloaders
    dataloaders = load_dataloaders(dataset, cfg)
    logger.info('Dataset red')

    # Getting train path
    train_path = get_path("train")

    # Build model
    model = build_model(cfg)
    logger.info('Model built')

    # Building loss fn and optimizer
    loss_fn = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    logger.info('Loss and optimizer built')

    # Adding class to idx
    if cfg.DATASET.NAME == 'lisaC':
        model.class_id_to_name = map_lisa_class_by_id

    elif cfg.DATASET.NAME == 'gtsrb':
        model.class_id_to_name = map_gtsrb_class_by_id

    else:
        raise ValueError(f"{cfg.DATASET.NAME} dataset doesn't exists")

    # Setting train parameters
    params = {}

    # Getting model name
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + \
        "x" + str(cfg.DATASET.IMAGE_SIZE)

    params["model_name"] = model_name
    params["dataset_name"] = cfg.DATASET.NAME
    params["num_classes"] = cfg.DATASET.NUM_CLASSES
    params["model_path"] = train_path
    params["num_epochs"] = cfg.SOLVER.EPOCHS
    params["dataloaders"] = dataloaders
    params["model"] = model.to(cfg.MODEL.DEVICE)
    params["optimizer"] = optimizer
    params["device"] = cfg.MODEL.DEVICE
    params["loss_fn"] = loss_fn

    logger.info('Training set up')

    # Model training
    dict_losses = training(params)

    out = {}
    out["losses"] = dict_losses
    out["model"] = model

    return out


def save_train_res(cfg, train_out, logger):

    # Getting model and losses
    model = train_out["model"]
    dict_losses = train_out["losses"]
    train_path = get_path('train')

    # Save model weights
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + \
        "x" + str(cfg.DATASET.IMAGE_SIZE)
    ckp_model = train_path + model_name + ".pth"

    checkpoint = {
        'arch': cfg.MODEL.NAME,
        'epoch': len(dict_losses["train_losses"]),
        'valid_f1score': dict_losses["valid_f1scores"][-1],
        'model_state_dict': model.state_dict(),
        'class_id_to_name': model.class_id_to_name
    }

    # Save model configuration
    model_cfg = {
        "init_exp_ratio": cfg.MODEL.INIT_EXP_RATIO,
        "exp_ratio": cfg.MODEL.EXP_RATIO,
        "max_fts": cfg.MODEL.MAX_FEATURES,
        "min_fts_ratio": cfg.MODEL.MIN_FEATURES_RATIO
    }

    # Save the model configuration
    pkl_file = train_path + model_name + "-cfg.pkl"
    pkl(pkl_file, model_cfg, mode=True)

    # Saving checkpoint
    torch.save(checkpoint, ckp_model)
    logger.info('Model saved')

    # Saving losses
    pkl_file = train_path + cfg.DATASET.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE) + "-train-losses.pkl"
    pkl(pkl_file, dict_losses, mode=True)
    logger.info('Losses saved')


def train_model(args, _logger):

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)
    cfg.DATASET.SAMPLES_PER_CLASS = get_samples_per_class(args.dataset_name)

    # Solver configuration
    cfg.SOLVER.LOSS_FN = 'focal'
    cfg.SOLVER.EPOCHS = args.num_epochs

    # Model configuration
    cfg.MODEL.NAME = 'egenet'

    # Training
    train_out = train(cfg, _logger)

    # Saving results
    save_train_res(cfg, train_out, _logger)


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('train')
    _logger = logging.getLogger('train')
    _logger.info('Train started')

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.SAMPLES_PER_CLASS = get_samples_per_class(args.dataset_name)
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)

    # Solver configuration
    cfg.SOLVER.LOSS_FN = 'focal'
    cfg.SOLVER.EPOCHS = args.num_epochs

    # Model configuration
    cfg.MODEL.NAME = "egenet"

    # Training
    train_out = train(cfg, _logger)
    _logger.info('Train finished')

    # Saving results
    save_train_res(cfg, train_out, _logger)
    _logger.info('Results saved')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, default='gtsrb',
                        help='Specify dataset name')
    parser.add_argument('--num_epochs', type=int, default=25,
                        help='Set the number of epochs')

    args = parser.parse_args()

    main(args)
