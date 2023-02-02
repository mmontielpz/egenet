'''
Script to the real-time of the model for Traffic Sign Classification
'''

import pathmagic

import os
import gc
import logging
import argparse

import pandas as pd

import torch.cuda as cuda
import torch.backends.cudnn as cudnn

from config import cfg, hooks

from modules.model import build_model
from modules.mltools import load_ckp
from modules.performance import ModelPerformance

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
    if cfg.MODEL.NAME == "nca":

        # Get model name
        model_name = cfg.DATASET.NAME.lower() + "_" + cfg.MODEL.NAME

        # Read saved model configuration
        saved_model_cfg = train_path + model_name + "_cfg.pkl"
        saved_model_cfg = pkl(saved_model_cfg, {}, mode=False)

        # Load model configuration
        cfg = set_model_cfg(saved_model_cfg, cfg)
        logger.info('Model configuration loaded')

    # Build model
    model = build_model(cfg)
    logger.info('Model built')

    # Check if custom model or state-of-the-art model
    if cfg.MODEL.NAME == "nca":

        # Loading model weights
        ckp_model = train_path + model_name + ".pth"

        ckp_cfg = {}
        ckp_cfg["model_ckp"] = ckp_model
        ckp_cfg["model"] = model
        ckp_cfg["cfg"] = cfg

        # Load weights
        model = load_ckp(ckp_cfg, mode=False)
        logger.info('Model weights loaded')

    # Send model to device
    model = model.to(cfg.MODEL.DEVICE)

    return model


def benchmark(berk_cfg):

    # Get benchmark configuration
    cfg = berk_cfg["cfg"]
    logger = berk_cfg["logger"]
    batch_size = berk_cfg["batch_size"]
    img_size = berk_cfg["img_size"]
    hooks = berk_cfg["hooks"]

    # Read model
    model = read_model(cfg, logger)

    # Create stats object to obtain model performance
    perf = ModelPerformance(hooks)

    # Benchmarking model (Batch size 32)
    infer_time, flops, mac, memf = perf.model_benchmark(
        model, input_shape=(batch_size, 3, img_size, img_size))

    # Get total model parameters
    model_params = perf.get_tot_params()

    # Clean all memory
    gc.collect()
    cuda.empty_cache()
    del model

    berk = {}
    berk["batch_size"] = batch_size
    berk["img_size"] = img_size
    berk["model_name"] = cfg.MODEL.NAME
    berk["params"] = model_params
    berk["infer_time"] = infer_time
    berk["flops"] = flops
    berk["mac"] = mac
    berk["memf"] = memf

    # Reset performance
    perf.reset_performance()
    del perf

    return berk


def add_results(data, df):

    col_names = ['batch size', 'img size', 'model', 'params (M)', 'flops (M)',
                 'mac (M)', 'memory footprint (mb)', 'inference time (ms)']

    # Append data
    df = df.append(pd.DataFrame(
        [[data["batch_size"], data["img_size"], data["model_name"],
         data["params"], data["flops"], data["mac"], data["memf"],
         data["infer_time"]]], columns=col_names), ignore_index=True)

    return df


def save_results(cfg, logger, berk):
    pass

    # col_names = ['model', 'params (M)', 'flops (M)', 'mac (M)', 'memory footprint (mb)', 'inference time (ms)']
    # df_perf = pd.DataFrame(columns=col_names)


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
    cfg.MODEL.NAME = args.model_name
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)

    # Set benchmark configuration
    berk_cfg = {
        "cfg": cfg,
        "logger": _logger,
        "batch_size": 32,
        "img_size": 256,
        "hooks": hooks
    }

    # Make benchmarking batch size (32)
    berk = benchmark(berk_cfg)
    _logger.info('Benchmark with batch size of 32')

    # Create data frame
    col_names = ['batch size', 'img size', 'model', 'params (M)', 'flops (M)',
                 'mac (M)', 'memory footprint (mb)', 'inference time (ms)']

    # Create data frame
    df_perf = pd.DataFrame(columns=col_names)

    # Add benchmark results
    res_perf = add_results(berk, df_perf)
    _logger.info('Adding benchmark results')

    # Make benchmarking batch size (1)
    berk_cfg["batch_size"] = 1
    berk = benchmark(berk_cfg)
    _logger.info('Benchmark with batch size of 1')

    # Add benchmark results
    res_perf = add_results(berk, res_perf)
    _logger.info('Adding benchmark results')

    # Save benchmark results
    results_path = get_path("results")
    csv_metrics = results_path + cfg.MODEL.NAME + "_perf_metrics.csv"
    res_perf.to_csv(csv_metrics)
    _logger.info('Adding benchmark results')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')

    parser.add_argument('--model_name', type=str, default='nca',
                        help='Specify model name')

    args = parser.parse_args()

    main(args)
