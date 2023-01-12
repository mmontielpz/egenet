'''
Script to evaluate model test results of Traffic Sign Dataset
'''

import pathmagic

import os
import gc
import logging
import argparse

import numpy as np
import torch.cuda as cuda

from config import cfg

from modules.utils import (
    pkl, _init_logger, get_path, get_num_classes
)

from modules.mltools import (
    topk_samples, compute_class_observations
)

from modules.vis import (
    plot_config, plot_curves, plot_cm, plot_multiclass_auc_roc,
   plot_class_auc_roc,
)

# Ignore noqa pep8
assert pathmagic


def get_results(cfg, logger):

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "legend.title_fontsize": 16,
        "text.usetex": True,
        "figure.figsize": [8, 8],
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    # Getting main paths
    train_path = get_path('train')
    res_path = get_path('results')

    # Setting pickle name
    pkl_name = cfg.DATASET.NAME + "_train_losses.pkl"
    pkl_file = train_path + pkl_name

    # Get losses to a dictionary
    dict_losses = {}
    dict_losses = pkl(pkl_file, dict_losses, False)

    # Save losses
    svg_file = train_path + cfg.DATASET.NAME + "_train_eval_losses.png"
    plot_curves(dict_losses, "loss", svg_file, debug=False)
    logger.info('Losses saved')

    # Save f1-scores
    svg_file = train_path + cfg.DATASET.NAME + "_train_eval_f1scores.png"
    plot_curves(dict_losses, "f1score", svg_file, debug=False)
    logger.info('F1scores saved')

    # Reading test results
    test_res = res_path + cfg.DATASET.NAME + "_test_res.pkl"
    test_metrics = {}
    test_metrics = pkl(test_res, test_metrics, False)

    # Getting confusion matrix
    test_cm = test_metrics.cm
    svg_file = res_path + cfg.DATASET.NAME + "_cm.png"
    plot_cm(test_cm, svg_file, cfg.DATASET.NUM_CLASSES, debug=False)
    logger.info('Confusion Matrix saved')

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "legend.title_fontsize": 16,
        "text.usetex": True,
        "figure.figsize": [8, 8],
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    # Get top 5 majority and minority class samples
    minor_samples, major_samples = topk_samples(cfg)

    # Get minor and major class ids
    minor_class_ids = list(minor_samples.keys())
    # major_class_ids = list(major_samples.keys())

    # TODO: Debugging
    # test_metrics.get_cm_cases()

    # Getting the first minor class id
    # print(minor_samples)
    # minor_class_id = minor_class_ids[0]
    # minor_class_samples = minor_samples[minor_class_id]

    # print(f'minor class id [{minor_class_id}]')
    # print(f'minor class num samples [{minor_class_samples}]')

    # # Confusion matrix tp, fp, tn, fn
    # cm_tp = test_metrics.get_class_tp(minor_class_id)
    # cm_fp = test_metrics.get_class_fp(minor_class_id)
    # cm_tn = test_metrics.get_class_tn(minor_class_id)
    # cm_fn = test_metrics.get_class_fn(minor_class_id)

    # print(f'confusion matrix [TP] = {cm_tp}')
    # print(f'confusion matrix [FP] = {cm_fp}')
    # print(f'confusion matrix [TN] = {cm_tn}')
    # print(f'confusion matrix [FN] = {cm_fn}')

    # Computing observations manually
    # manual_tp, manual_fp, manual_tn, manual_fn = \
    #     compute_class_observations(minor_class_id, test_metrics.gt_values,
    #                                test_metrics.pred_values,
    #                                test_metrics.prob_values, 0.5)

    # print(f'manual [TP] = {manual_tp}')
    # print(f'manual [FP] = {manual_fp}')
    # print(f'manual [TN] = {manual_tn}')
    # print(f'manual [FN] = {manual_fn}')

    ### DEBUGGING

    # Selecting random minor class

    # minor_class_id = minor_class_ids[0]
    # minor_class_samples = minor_samples[minor_class_id]

    plot_class_auc_roc(tprs, fprs, auc, fig_name, debug=False)

    # Create vector of thresholds
    # thresholds = np.arange(0.0, 1.05, 0.05)

    # data = {}
    # data["gt"] = test_metrics.gt_values
    # data["pred"] = test_metrics.pred_values
    # data["prob"] = test_metrics.prob_values

    # svg_file = res_path + cfg.DATASET.NAME + "_minor_multiclass_auroc.png"
    # plot_multiclass_auc_roc(minor_class_ids, data, thresholds,
    #                         svg_file, debug=False)


def main(args):

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('eval')
    _logger = logging.getLogger('eval')
    _logger.info('Evaluation started')

    # Cleaning memory
    gc.collect()
    cuda.empty_cache()

    # Dataset configuration
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.TASK = args.dataset_task
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)

    # Getting results
    get_results(cfg, _logger)
    _logger.info('Evaluation finished')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')
    parser.add_argument('--dataset_task', type=str, default='C',
                        help='Specify dataset type')

    args = parser.parse_args()

    main(args)
