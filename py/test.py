'''
Script to test model for Traffic Sign Dataset
'''

import pathmagic

import os
import gc
import logging
import argparse

import torch.cuda as cuda

from config import (
    cfg, map_gtsrb_class_by_id, map_lisa_class_by_id
)

from modules.model import build_model

from modules.utils import (
    pkl, _init_logger, get_path, get_num_classes, set_model_cfg,
    get_samples_per_class
)

from modules.mltools import (
    load_dataset, load_dataloaders, build_loss, build_optimizer, testing,
    load_ckp
)


# Ignore noqa pep8
assert pathmagic


def test(cfg, logger):

    # Loading dataset
    dataset = load_dataset(cfg)

    # Loading dataloaders
    dataloaders = load_dataloaders(dataset, cfg)
    logger.info('Dataset red')

    # Getting train path
    train_path = get_path("train")

    # Get model name
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE)

    # Read saved model configuration
    saved_model_cfg = train_path + model_name + "-cfg.pkl"
    saved_model_cfg = pkl(saved_model_cfg, {}, mode=False)

    # Load model configuration
    cfg = set_model_cfg(saved_model_cfg, cfg)

    # Build model
    model = build_model(cfg)
    logger.info('Model built')

    # Loading model weights
    ckp_model = train_path + model_name + ".pth"

    ckp_cfg = {}
    ckp_cfg["model_ckp"] = ckp_model
    ckp_cfg["model"] = model
    ckp_cfg["cfg"] = cfg

    # Load weights
    model = load_ckp(ckp_cfg, mode=False)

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

    params["num_classes"] = cfg.DATASET.NUM_CLASSES
    params["model_path"] = train_path
    params["num_epochs"] = 1
    params["dataloaders"] = dataloaders
    params["model"] = model.to(cfg.MODEL.DEVICE)
    params["optimizer"] = optimizer
    params["device"] = cfg.MODEL.DEVICE
    params["loss_fn"] = loss_fn

    logger.info('Testing set up')

    # Model testing
    test_out = testing(params)

    return test_out


def save_test_out(cfg, test_out, logger):

    # Setting pickle name
    pkl_name = cfg.DATASET.NAME + "x" + str(cfg.DATASET.IMAGE_SIZE) \
        + "-test-res.pkl"
    res_path = get_path("results")
    pkl_file = res_path + pkl_name

    # Saving test results
    pkl(pkl_file, test_out, mode=True)
    logger.info('Test output saved')


def test_model(args, _logger):

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)
    cfg.DATASET.SAMPLES_PER_CLASS = get_samples_per_class(args.dataset_name)

    # Model configuration
    cfg.MODEL.NAME = args.model_name

    # Testing
    test_out = test(cfg, _logger)

    # Saving results
    save_test_out(cfg, test_out, _logger)


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('test')
    _logger = logging.getLogger('test')
    _logger.info('Test started')

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)
    cfg.DATASET.SAMPLES_PER_CLASS = get_samples_per_class(args.dataset_name)

    # Model configuration
    cfg.MODEL.NAME = args.model_name

    # Training
    test_out = test(cfg, _logger)
    _logger.info('Test finished')

    # Saving results
    save_test_out(cfg, test_out, _logger)
    _logger.info('Results saved')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')
    parser.add_argument('--model_name', type=str, default='egenet',
                        help='Specify model name')

    args = parser.parse_args()

    main(args)
