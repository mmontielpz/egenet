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
    plot_config, plot_curves, plot_cm, plot_classification,
    show_batch, plot_clear, plot_multiclass_auc_roc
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

    # Save inferences
    inference_results = []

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

        # Create plot name
        plot_name = png_name + "-" + eval_type

        # Compute means probs
        max_prob = np.max(top_probs.cpu().numpy())

        # Save results
        results = [max_prob, sample, prediction, plot_name]

        # Save complete results
        inference_results.append(results)

    # Extract all mean probs in order to map the results
    probs = [result[0] for result in inference_results]

    # Find best result
    best_idxs = sorted(range(len(probs)),
                       key=lambda i: probs[i], reverse=True)[:1]

    # Find worst result
    worst_idxs = sorted(range(len(probs)), key=lambda i: probs[i])[:1]

    # Get top best and worst results
    best_res = [inference_results[i] for i in best_idxs]
    best_res[0][-1] += "-best-"

    # Get top worst and best
    worst_res = [inference_results[i] for i in worst_idxs]
    worst_res[0][-1] += "-worst-"

    # Merge results
    results = best_res + worst_res

    # Plot each one
    for res in results:

        # Extract results
        sample = res[1]
        prediction = res[2]
        plot_name = res[-1]

        # Plot classification
        plot_classification(dataset_name, sample, prediction, plot_name)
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

    all_classes = {k: class_samples[k] for k in list(class_samples)}

    # top samples
    top_samples = {}

    top_samples["minor"] = minor_classes
    top_samples["major"] = major_classes
    top_samples["all"] = all_classes

    return top_samples


def get_macro_res(test, samples, eval_type="minor"):

    col_names = [eval_type, 'accuracy', 'mauroc', 'f1-score', 'prec', 'rec']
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

    # Getting class accs
    class_accs = [round(acc, 4) for acc in accs]

    # Getting MAUROC
    mauroc, _, _ = test.get_auroc()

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
    mauroc = np.mean(mauroc)

    # Rounding results
    acc = round(acc, 4)
    acc = acc * 100
    prec = round(prec, 4)
    rec = round(rec, 4)
    f1score = round(f1score, 4)
    mauroc = round(mauroc, 4)

    res = {}

    res["class_accs"] = class_accs
    res["acc"] = acc
    res["prec"] = prec
    res["rec"] = rec
    res["f1score"] = f1score
    res["mauroc"] = mauroc

    # Append data
    df_metrics = df_metrics.append(pd.DataFrame(
        [[eval_type, acc, mauroc, f1score, prec, rec]],
        columns=col_names), ignore_index=True)

    return df_metrics, class_accs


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
    svg_file = results_name + "-train-eval-losses.svg"
    plot_curves(train_metrics, "loss", svg_file, debug=False)
    plot_clear()
    logger.info('Losses saved')

    # Save f1-scores
    svg_file = results_name + "-train-eval-f1scores.svg"
    plot_curves(train_metrics, "f1score", svg_file, debug=False)
    plot_clear()
    logger.info('F1scores saved')

    # Reading test results
    test_res = results_name + "-test-res.pkl"
    test_metrics = {}
    test_metrics = pkl(test_res, test_metrics, False)

    # Reading valid results
    val_res = results_name + "-val-res.pkl"
    val_metrics = {}
    val_metrics = pkl(val_res, val_metrics, False)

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
    svg_file = results_name + "-cm.svg"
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
    acc = metrics.compute_total_accuracy()
    acc = round(acc, 4)
    acc = acc * 100

    # Save general results
    acc_res = {"set": "test", "accuracy": acc}

    # Save general results
    df_res = pd.DataFrame([acc_res])
    csv_metrics = results_name + "-generic-acc-res.csv"
    df_res.to_csv(csv_metrics)
    logger.info('General accuracy saved')

    # General Results
    gen_res = {}

    gen_res["valid"] = train_metrics["valid_macro_f1score"]
    gen_res["test"] = test_metrics["f1score"]

    # Save general results
    val_res = {"set": "valid", "f1-score": gen_res["valid"]}
    df_res = pd.DataFrame([val_res])

    test_res = {"set": "test", "f1-score": gen_res["test"]}
    df_res = df_res.append(test_res, ignore_index=True)

    csv_metrics = results_name + "-gen-res-metrics.csv"
    df_res.to_csv(csv_metrics)
    logger.info('Generic results saved')

    # Get major, minor results
    top_samples = get_top_samples(cfg.DATASET.NAME, num_samples=4)

    # Adding all class samples
    num_classes = get_num_classes(cfg.DATASET.NAME)
    class_ids = list(class_id for class_id in range(num_classes))
    top_samples["all"] = class_ids

    # TEST RESULTS
    # Getting all general results for test set
    macro_res, class_accs = get_macro_res(test_metrics["metrics"],
                                          top_samples, eval_type="all")

    res_accs = results_name + "-test-class-accs.txt"

    # Open the file in write mode
    with open(res_accs, 'w') as file:
        # Iterate over the accuracies and write each one to a new line in the file
        for accuracy in class_accs:
            file.write(str(accuracy) + '\n')

    logger.info('All TEST class accuracies saved')

    csv_metrics = results_name + "-all-test-metrics.csv"
    macro_res.to_csv(csv_metrics)
    logger.info('All TEST metrics saved')

    # Getting macro minor results
    macro_res, _ = get_macro_res(test_metrics["metrics"],
                                 top_samples, eval_type="minor")

    # Save evaluation results
    csv_metrics = results_name + "-minor-test-metrics.csv"
    macro_res.to_csv(csv_metrics)
    logger.info('Minor TEST metrics saved')

    # Getting macro major results
    macro_res, _ = get_macro_res(test_metrics["metrics"],
                                 top_samples, eval_type="major")

    # Save evaluation results
    csv_metrics = results_name + "-major-test-metrics.csv"
    macro_res.to_csv(csv_metrics)
    logger.info('Major TEST metrics saved')

    # VAL RESULTS
    # Getting all general results for test set
    macro_res, _ = get_macro_res(val_metrics["metrics"],
                                 top_samples, eval_type="all")

    csv_metrics = results_name + "-all-val-metrics.csv"
    macro_res.to_csv(csv_metrics)
    logger.info('All VAL metrics saved')

    # Getting macro minor results
    macro_res, _ = get_macro_res(val_metrics["metrics"],
                                 top_samples, eval_type="minor")

    # Save evaluation results
    csv_metrics = results_name + "-minor-val-metrics.csv"
    macro_res.to_csv(csv_metrics)
    logger.info('Minor VAL metrics saved')

    # Getting macro major results
    macro_res, _ = get_macro_res(val_metrics["metrics"],
                                 top_samples, eval_type="major")

    # Save evaluation results
    csv_metrics = results_name + "-major-val-metrics.csv"
    macro_res.to_csv(csv_metrics)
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
    get_inferences("all", top_samples, cfg.DATASET.NAME, results_name)
    logger.info('All inferences saved')

    # Inference Classification
    get_inferences("minor", top_samples, cfg.DATASET.NAME, results_name)
    logger.info('Minor inferences saved')

    # Inference Classification
    get_inferences("major", top_samples, cfg.DATASET.NAME, results_name)
    logger.info('Major inferences saved')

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

    """
    # Get top 5 majority and minority class samples
    minor_samples, major_samples = topk_samples(cfg, topk=4)

    # Get minor and major class ids
    minor_classes = list(minor_samples.keys())

    # Getting tprs, fprs and aurocs
    auroc, tpr, fpr = metrics.get_auroc()

    # Get minor tprs, fprs and aurocs
    minor_tprs = [tpr.get(cls_id) for cls_id in minor_classes]
    minor_fprs = [fpr.get(cls_id) for cls_id in minor_classes]
    minor_aurocs = [auroc.get(cls_id) for cls_id in minor_classes]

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

    # Create figure name
    png_name = results_name + "-multi-class-minors-auroc"

    # Getting the class names
    class_names = [map_class(cfg.DATASET.NAME, "id", minor_class)
                   for minor_class in minor_classes]

    # Plot Multi Class
    plot_multiclass_auc_roc(minor_tprs, minor_fprs, minor_aurocs,
                            png_name, class_names)
    plot_clear()
    logger.info('Multi-Class Minority AUROC curve saved')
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
