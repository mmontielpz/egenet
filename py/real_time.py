'''
Script to the real-time of the model for Traffic Sign Classification
'''

import pathmagic

import os
import gc
import torch
import logging
import argparse

import pandas as pd

import torch.cuda as cuda
import torch.backends.cudnn as cudnn

from config import cfg, hooks

from modules.model import build_model
# from modules.mltools import load_ckp
from modules.performance import Performance

from modules.utils import _init_logger, get_path

# Ignore noqa pep8
assert pathmagic

cudnn.benchmark = True


def read_model(cfg, logger):

    # Getting train path
    # train_path = get_path("train")

    # Check if custom model or state-of-the-art model
    # if cfg.MODEL.NAME == "egenet":

    #     # Get model name
    #     model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
    #         str(cfg.DATASET.IMAGE_SIZE)

    #     # Read saved model configuration
    #     saved_model_cfg = train_path + model_name + "-cfg.pkl"
    #     saved_model_cfg = pkl(saved_model_cfg, {}, mode=False)

    #     # Load model configuration
    #     cfg = set_model_cfg(saved_model_cfg, cfg)
    #     logger.info('Model configuration loaded')

    # Build model
    model = build_model(cfg)
    logger.info('Model built')

    # Check if custom model or state-of-the-art model
    # if cfg.MODEL.NAME == "egenet":

    #     # Loading model weights
    #     ckp_model = train_path + model_name + ".pth"

    #     ckp_cfg = {}
    #     ckp_cfg["model_ckp"] = ckp_model
    #     ckp_cfg["model"] = model
    #     ckp_cfg["cfg"] = cfg

    #     # Load weights
    #     model = load_ckp(ckp_cfg, mode=False)
    #     logger.info('Model weights loaded')

    # Send model to device
    model = model.to(cfg.MODEL.DEVICE)

    # Create model name
    model_name = cfg.MODEL.NAME + "x" + str(cfg.DATASET.IMAGE_SIZE)

    return model, model_name


def benchmark(berk_cfg):

    # Get benchmark configuration
    cfg = berk_cfg["cfg"]
    logger = berk_cfg["logger"]
    batch_size = berk_cfg["batch_size"]
    img_size = berk_cfg["img_size"]
    hooks = berk_cfg["hooks"]

    # Read model
    model, model_name = read_model(cfg, logger)

    # Create stats object to obtain model performance
    perf = Performance(hooks)

    # Benchmarking model
    tot_fps, fps, infer_time, flops, mac, memf, params, layers_info \
        = perf.model_benchmark(model,
                               input_shape=(batch_size, 3, img_size, img_size))

    # Dummy input data tensor
    x = torch.randn(1, 3, img_size, img_size)

    # Dummy target tensor
    shape = (1, cfg.DATASET.NUM_CLASSES)
    y = torch.rand(*shape).long()

    # Send to cuda
    x, y = x.to("cuda"), y.to("cuda")

    # Benchmark forward and backward times
    fwd_time, bwd_time = perf.get_model_fwd_bwd_time(model, x, y)

    # Clean all memory
    gc.collect()
    cuda.empty_cache()
    del model

    berk = {}
    berk["model_cfg"] = model_name
    berk["batch_size"] = batch_size
    berk["img_size"] = img_size
    berk["model_name"] = cfg.MODEL.NAME
    berk["params"] = params
    berk["tot_fps"] = tot_fps
    berk["fps"] = fps
    berk["infer_time"] = infer_time
    berk["fwd_time"] = fwd_time
    berk["bwd_time"] = bwd_time
    berk["flops"] = flops
    berk["mac"] = mac
    berk["memf"] = memf
    berk["info"] = layers_info

    # Reset performance
    perf.reset_performance()
    del perf

    return berk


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
    cfg.DATASET.NUM_CLASSES = 43

    # Set benchmark configuration
    berk_cfg = {
        "cfg": cfg,
        "logger": _logger,
        "batch_size": 1,
        "img_size": cfg.DATASET.IMAGE_SIZE,
        "hooks": hooks
    }

    # Make benchmarking batch size (1)
    berk = benchmark(berk_cfg)
    _logger.info('Benchmark with batch size of 1')

    # Extract layers and blocks info
    info = berk.pop("info")
    tot_fps = berk.pop("tot_fps")

    # Create data frames
    df_perf = pd.DataFrame([berk])
    df_layers = pd.DataFrame(info)

    # Save benchmark results
    results_path = get_path("results")
    res_fps = results_path + berk["model_cfg"] + "-perf-fps.txt"

    # Open the file in write mode
    with open(res_fps, 'w') as file:

        # Iterate over the accuracies and write each one to a new line in the
        # file
        for fps in tot_fps:
            file.write(str(fps) + '\n')

    csv_metrics = results_path + berk["model_cfg"] + "-perf-metrics.csv"
    df_perf.to_csv(csv_metrics)
    csv_metrics = results_path + berk["model_cfg"] + "-layers-info.csv"
    df_layers.to_csv(csv_metrics)
    _logger.info('Saved benchmark results')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_name', type=str, default='egenet',
                        help='Specify model name')

    args = parser.parse_args()

    main(args)
