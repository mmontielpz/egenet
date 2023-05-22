'''
Script to evaluate model test results of Traffic Sign Dataset
'''

import pathmagic

import os
import gc
import sys
import math
import torch
import logging
import argparse

import numpy as np
import pandas as pd
import torch.cuda as cuda

from config import cfg, map_class

from modules.model import build_model

from torchvision.transforms import ToPILImage
import torchvision.transforms as transforms

from modules.utils import (
    pkl, _init_logger, get_path, get_num_classes,
    count_samples, get_major_minor_classes,
    compute_avg
)

from modules.mltools import (
    predict, inv_norm, load_dataset, load_dataloaders, load_ckp,
    topk_samples, compute_topn_accuracy, get_random_samples
)

from modules.vis import (
    plot_config, plot_curves, plot_cm, plot_class_auc_roc,
    plot_classification, show_batch, plot_clear
)

# Ignore noqa pep8
assert pathmagic


def top_accs(dataset_name):

    col_names = ["Top-N", "Accuracy"]
    df_accs = pd.DataFrame(columns=col_names)

    # Load dataset
    datasets = load_dataset(cfg)

    # Load dataloaders
    dataloaders = load_dataloaders(datasets, cfg)
    dataloader = dataloaders["test"]

    # Load model
    model = build_model(cfg)

    # Load model weights
    train_path = get_path("train")
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE) + "-best.pth"
    ckp_model = train_path + model_name

    ckp_cfg = {}
    ckp_cfg["cfg"] = cfg
    ckp_cfg["model_ckp"] = ckp_model
    ckp_cfg["model"] = model

    # Load weights
    model = load_ckp(ckp_cfg, mode=False)

    # Send model to device
    model = model.to("cuda")

    # Top-N accuracies
    # def compute_tot_accuracy(self):
    acc_1 = compute_topn_accuracy(model, dataloader, k=1)
    acc_5 = compute_topn_accuracy(model, dataloader, k=5)

    # Append data
    df_accs = df_accs.append(pd.DataFrame(
        [["Top-1", acc_1]],
        columns=col_names), ignore_index=True)

    df_accs = df_accs.append(pd.DataFrame(
        [["Top-5", acc_5]],
        columns=col_names), ignore_index=True)

    return df_accs


def get_inferences(eval_type, samples, dataset_name, png_name):

    # Load dataset
    datasets = load_dataset(cfg)
    dataset = datasets["test"]

    # Load model
    model = build_model(cfg)

    # Load model weights
    train_path = get_path("train")
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE) + "-best.pth"
    ckp_model = train_path + model_name

    ckp_cfg = {}
    ckp_cfg["cfg"] = cfg
    ckp_cfg["model_ckp"] = ckp_model
    ckp_cfg["model"] = model

    # Load weights
    model = load_ckp(ckp_cfg, mode=False)

    # Resize transformation
    resize_transform = transforms.Compose([
        transforms.Resize((56, 56)),
        transforms.ToTensor()
    ])

    # Getting classes ids
    classes_ids = samples[eval_type]

    for class_id in classes_ids:

        # Get class name
        class_name = model.class_id_to_name[class_id]

        # Get sample from dataset
        img, label = dataset.get_item_by_class(class_name)

        # Make prediction
        top_probs, top_labels, top_classes = predict(img, model)
        prediction = (top_probs, top_labels, top_classes)

        # Create sample to plot
        img = inv_norm(img)

        # Convert torch to PIL
        img = ToPILImage()(img)

        # Resize img
        img = resize_transform(img)

        img = torch.permute(img, (1, 2, 0))
        label = model.class_id_to_name[label.item()]
        sample = (img, label)

        # Plot classification
        plot_classification(sample, prediction, png_name + "-" + eval_type)
        plot_clear()


def get_top_samples(dataset_name, num_samples=5):

    # Read dataset
    dataset_path = "/workspace/nca2022/data/" + dataset_name + "/"
    csv_dataset = dataset_path + "gt_dataset.csv"
    df_dataset = pd.read_csv(csv_dataset, sep=";", engine="python")

    # Get samples by class
    class_samples = count_samples(dataset_name, df_dataset)

    # Getting minor and major class samples
    minor_classes, major_classes = get_major_minor_classes(class_samples,
                                                           num_samples)
    # top samples
    top_samples = {}

    top_samples["minor"] = minor_classes
    top_samples["major"] = major_classes

    return top_samples


def get_macro_res(test, samples, eval_type="minor"):

    col_names = [eval_type, 'accuracy', 'f1-score', 'prec', 'rec']
    df_metrics = pd.DataFrame(columns=col_names)

    if eval_type.lower() != "all":
        # Getting samples type
        samples = samples[eval_type]
        class_ids = list(samples.keys())

    else:
        # Getting the number of classes
        class_ids = samples[eval_type]

    accs = []
    precs = []
    recs = []
    f1scores = []

    for class_id in class_ids:

        # Getting prec, rec and f1-score for specific class
        acc = test.compute_class_accuracy(class_id)
        prec = test.compute_class_prec(class_id)
        rec = test.compute_class_rec(class_id)
        f1score = test.compute_class_f1score(class_id)

        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        f1scores.append(f1score)

    # Convert to np array
    acc = np.array(accs)
    prec = np.array(precs)
    rec = np.array(rec)
    f1score = np.array(f1scores)

    # Getting mean
    acc = np.mean(acc)
    prec = np.mean(prec)
    rec = np.mean(rec)
    f1score = np.mean(f1score)

    # Rounding results
    acc = round(acc, 4)
    acc = acc * 100
    prec = round(prec, 4)
    rec = round(rec, 4)
    f1score = round(f1score, 4)

    res = {}

    res["acc"] = acc
    res["prec"] = prec
    res["rec"] = rec
    res["f1score"] = f1score

    # Append data
    df_metrics = df_metrics.append(pd.DataFrame(
        [[eval_type, acc, f1score, prec, rec]],
        columns=col_names), ignore_index=True)

    return df_metrics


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
        "text.usetex": False,
        "figure.figsize": [8, 8],
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    # Getting main paths
    train_path = get_path('train')
    res_path = get_path('results')

    # Setting the base results name
    results_name = res_path + cfg.DATASET.NAME.lower() + "x" + \
        str(cfg.DATASET.IMAGE_SIZE)

    # Setting pickle name
    pkl_name = cfg.DATASET.NAME.lower() + "x" + str(cfg.DATASET.IMAGE_SIZE) \
        + "-train-losses.pkl"
    pkl_file = train_path + pkl_name

    # Get losses to a dictionary
    train_metrics = {}
    train_metrics = pkl(pkl_file, train_metrics, False)

    # Training performance
    csv_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE) + "-global-losses.csv"
    csv_file = train_path + csv_name

    df_train_perf = pd.read_csv(csv_file, sep=",", engine="python")

    # Compute training performance
    epochs = df_train_perf.iloc[-1]['epoch']
    epoch_time = df_train_perf['epoch time'].tolist()
    step_time = df_train_perf['step execution time'].tolist()
    throughput = df_train_perf['throughput'].tolist()

    # Compute avg of the all variables
    epoch_time = compute_avg(epoch_time)
    step_time = compute_avg(step_time)
    throughput = compute_avg(throughput)

    # Estimate the total training time
    epoch_time /= 1000
    train_time = epoch_time * epochs
    train_time /= 60

    # Rounding
    epoch_time = math.ceil(epoch_time)
    step_time = math.ceil(step_time)
    throughput = math.ceil(throughput)
    train_time = round(train_time, 2)

    # Save general results
    data = {
        'epoch_time (sec)': epoch_time,
        'step_time (ms)': step_time,
        'throughput (samples/sec)': throughput,
        'train time (min)': train_time,
    }

    idx = ['row1']

    df_train_perf = pd.DataFrame(data, index=idx)
    csv_metrics = results_name + "-train-perf-metrics.csv"

    df_train_perf.to_csv(csv_metrics)
    logger.info('Train performance metrics saved')

    # Save losses
    svg_file = results_name + "-train-eval-losses.png"
    plot_curves(train_metrics, "loss", svg_file, debug=False)
    plot_clear()
    logger.info('Losses saved')

    # Save f1-scores
    svg_file = results_name + "-train-eval-f1scores.png"
    plot_curves(train_metrics, "f1score", svg_file, debug=False)
    plot_clear()
    logger.info('F1scores saved')

    # Reading test results
    test_res = results_name + "-test-res.pkl"
    test_metrics = {}
    test_metrics = pkl(test_res, test_metrics, False)

    if cfg.DATASET.NAME.lower() == "lisac":
        fig_size = [16, 16]

    elif cfg.DATASET.NAME.lower() == "gtsrb":
        fig_size = [8, 8]

    else:
        raise ValueError(f"The dataset name {cfg.DATASET.NAME} doesn't exists")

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
        "text.usetex": False,
        "figure.figsize": fig_size,
        "figure.dpi": 300,
    }

    # Getting confusion matrix
    test_cm = test_metrics["metrics"].cm
    svg_file = results_name + "-cm.png"
    plot_cm(cfg.DATASET.NAME, test_cm, svg_file,
            cfg.DATASET.NUM_CLASSES, debug=False)
    plot_clear()
    logger.info('Confusion Matrix saved')

    # Getting Top-1/5 accuracy
    res_accs = top_accs(cfg.DATASET.NAME)

    # Save general results
    csv_metrics = results_name + "-top-accs-metrics.csv"
    res_accs.to_csv(csv_metrics)
    logger.info('Top accuracies saved')

    # General Accuracy
    metrics = test_metrics["metrics"]
    print(metrics.cm)
    sys.exit()

    """
    # General Accuracy
    metrics = test_metrics["metrics"]
    metrics.get_tot_cases()
    acc = metrics.compute_tot_accuracy()
    acc = round(acc, 4)
    acc = acc * 100

    # Save general results
    col_names = ['set', 'accuracy']
    df_res = pd.DataFrame(columns=col_names)

    # Append data
    df_res = df_res.append(pd.DataFrame([["test", acc]],
                                        columns=col_names), ignore_index=True)

    # Save general results
    csv_metrics = results_name + "-generic-acc-res.csv"
    df_res.to_csv(csv_metrics)
    logger.info('General accuracy saved')
    """

    # General Results
    gen_res = {}

    gen_res["valid"] = train_metrics["valid_macro_f1score"]
    gen_res["test"] = test_metrics["f1score"]

    # Save general results
    col_names = ['set', 'f1-score']
    df_res = pd.DataFrame(columns=col_names)

    # Append data
    df_res = df_res.append(pd.DataFrame(
        [["valid", gen_res["valid"]]],
        columns=col_names), ignore_index=True)

    # Append data
    df_res = df_res.append(pd.DataFrame(
        [["test", gen_res["test"]]],
        columns=col_names), ignore_index=True)

    # Save general results
    csv_metrics = results_name + "-gen-res-metrics.csv"
    df_res.to_csv(csv_metrics)
    logger.info('Generic results saved')

    # Get major, minor results
    top_samples = get_top_samples(cfg.DATASET.NAME, num_samples=4)

    # Adding all class samples
    num_classes = get_num_classes(cfg.DATASET.NAME)
    class_ids = list(class_id for class_id in range(num_classes))
    top_samples["all"] = class_ids

    # Getting all general results for test set
    minor_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="all")

    # Save evaluation results
    csv_metrics = results_name + "-all-test-metrics.csv"
    minor_res.to_csv(csv_metrics)
    logger.info('All metrics saved')

    # Getting macro minor results
    minor_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="minor")

    # Save evaluation results
    csv_metrics = results_name + "-minor-test-metrics.csv"
    minor_res.to_csv(csv_metrics)
    logger.info('Minor metrics saved')

    # Getting macro major results
    major_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="major")

    # Save evaluation results
    csv_metrics = results_name + "-major-test-metrics.csv"
    major_res.to_csv(csv_metrics)
    logger.info('Major metrics saved')

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "legend.title_fontsize": 24,
        "text.usetex": False,
        # "figure.figsize": [8, 8],
        "figure.figsize": [22, 22],
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)

    # Inference Classification
    get_inferences("minor", top_samples, cfg.DATASET.NAME, results_name)
    logger.info('Minor inferences saved')

    plot_cfg = {
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "lines.markersize": 2,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "legend.title_fontsize": 18,
        "text.usetex": False,
        # "figure.figsize": [8, 8],
        "figure.figsize": [24, 24],
        "figure.dpi": 96,
    }

    plot_config(plot_cfg)

    # Load dataset
    datasets = load_dataset(cfg)
    dataset = datasets["test"]

    # Getting a batch of samples
    n_samples = 12
    rand_samples = get_random_samples(cfg.DATASET.NAME, dataset, n_samples)

    # Display Batch
    show_batch(rand_samples, results_name)
    plot_clear()
    logger.info('Show batch saved')


    # Get top 5 majority and minority class samples
    # minor_samples, major_samples = topk_samples(cfg, topk=4)

    # # Get minor and major class ids
    # minor_classes = list(minor_samples.keys())
    # print(minor_classes)

    # # Metrics tests
    # # metrics.compute_class_roc(minor_classes[1], True)
    # metrics = test_metrics["metrics"]
    # # obvs = metrics.compute_multiclass_observations(minor_classes[1])
    # obvs = metrics.compute_multiclass_observations()
    # print(obvs.loc[obvs["class id"] == 1])

    """
    # Getting the minor class (class id 19)
    minor_class = minor_classes[1]

    # Getting the total observations of the minor class (tp, fp, tn, fn)
    print()
    print("[DEBUG] Class Observations")
    print(f'[DEBUG] TP: {tp}')
    print(f'[DEBUG] FP: {fp}')
    print(f'[DEBUG] TN: {tn}')
    print(f'[DEBUG] FN: {fn}')
    print()

    tot_tp = tp[minor_class, :]
    tot_fp = fp[minor_class, :]
    tot_tn = tn[minor_class, :]
    tot_fn = fn[minor_class, :]

    print()
    print("[DEBUG] Minor Class Observations")
    print(f'[DEBUG] TP: {tot_tp}')
    print(f'[DEBUG] FP: {tot_fp}')
    print(f'[DEBUG] TN: {tot_tn}')
    print(f'[DEBUG] FN: {tot_fn}')
    print()


    # Setting data
    thresholds = np.arange(0.0, 1.05, 0.05)

    data = {
        "gt": metrics.gt_values,
        "pred": metrics.pred_values,
        "prob": metrics.prob_values,
    }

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
        "text.usetex": False,
        "figure.figsize": [12, 12],
        "figure.dpi": 300,
    }

    plot_config(plot_cfg)


     compute_class_roc(self, class_idx, debug=False):

    for minor_class in minor_classes:

        # Computing the roc points and auc value
        roc_points, auc, debug_metrics = compute_class_roc(cfg.DATASET.NAME,
                                                           minor_class,
                                                           data["gt"],
                                                           data["pred"],
                                                           data["prob"],
                                                           thresholds,
                                                           True)

        # Getting class name
        class_name = map_class(cfg.DATASET.NAME, "id", minor_class)

        # Fixed class names
        class_name = class_name.replace(" ", "")
        class_name = class_name.replace("/", "")

        print()
        print(f'[DEBUG] TOTAL METRICS CLASS: {class_name}')
        print(f'{debug_metrics}')
        print()

        print()
        print("[DEBUG] ROC POINTS")
        print(f'[DEBUG] Class Name: {class_name}')
        print(f'[DEBUG] {roc_points}')
        print()

        # Create figure name
        png_name = results_name + "-" + class_name + "-minor-auc-roc"

        # Plotting Individual Minority AUC-ROC Class curve
        plot_class_auc_roc(roc_points, auc, png_name)
        plot_clear()
        logger.info('Minority Class AUC-ROC curve saved')

    """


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
    cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)

    # Getting results
    get_results(cfg, _logger)
    _logger.info('Evaluation finished')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset_name', type=str, default='gtsrb',
                        help='Specify dataset name')

    args = parser.parse_args()

    main(args)
