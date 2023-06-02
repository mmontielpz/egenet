'''
Script to the real-time of the model for Traffic Sign Classification
'''

import pathmagic

import os
import gc
import logging
import argparse

import torch
import torch.cuda as cuda
import torch.backends.cudnn as cudnn

from config import cfg, hooks

from modules.model import build_model
from modules.performance import Performance

from modules.utils import (
    pkl, _init_logger, get_path, set_model_cfg, get_num_classes
)

# Ignore noqa pep8
assert pathmagic

cudnn.benchmark = True


def read_model(cfg, logger):

    # Getting train path
    train_path = get_path("train")

    # Check if custom model or state-of-the-art model
    if cfg.MODEL.NAME == "egenet":

        # Get model name
        model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
            str(cfg.DATASET.IMAGE_SIZE)

        # Read saved model configuration
        saved_model_cfg = train_path + model_name + "-cfg.pkl"
        saved_model_cfg = pkl(saved_model_cfg, {}, mode=False)

        # Load model configuration
        cfg = set_model_cfg(saved_model_cfg, cfg)
        logger.info('Model configuration loaded')

    # Build model
    model = build_model(cfg)
    logger.info('Model built')

    # Check if custom model or state-of-the-art model
    if cfg.MODEL.NAME == "egenet":

        # Loading model checkpoint
        ckp_model = train_path + model_name + "-best.pth"
        model_ckp = torch.load(ckp_model, map_location="cpu")

        # Getting model weights
        model_weights = model_ckp["model_state_dict"]
        model.load_state_dict(model_weights)
        model.eval()
        logger.info('Model weights loaded')

    # Send model to device
    model = model.to(cfg.MODEL.DEVICE)

    return model


def perf_benchmark(berk_cfg):

    # Get benchmark configuration
    cfg = berk_cfg["cfg"]
    logger = berk_cfg["logger"]
    runs = berk_cfg["runs"]
    img_size = berk_cfg["img_size"]
    hooks = berk_cfg["hooks"]

    # Read model
    model = read_model(cfg, logger)

    # Create stats object to obtain model performance
    perf = Performance(hooks)

    # Run Tests
    perf.run_test(img_size, model, runs)

    # Clean all memory
    gc.collect()
    cuda.empty_cache()
    del model

    # Reset performance
    perf.reset_performance()
    del perf


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('real-time')
    _logger = logging.getLogger('real-time')
    _logger.info('Real-Time evaluation started')

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.MODEL.NAME = args.model
    cfg.DATASET.NAME = "gtsrb"
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)

    # Set benchmark configuration
    berk_cfg = {
        "cfg": cfg,
        "logger": _logger,
        "runs": args.runs,
        "img_size": cfg.DATASET.IMAGE_SIZE,
        "hooks": hooks
    }

    # Make benchmarking batch size (1)
    perf_benchmark(berk_cfg)
    _logger.info('Finished performance run tests')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='egenet',
                        help='Specify model name')

    parser.add_argument('--runs', type=int, default=30,
                        help='Number of max runs')

    args = parser.parse_args()

    main(args)
