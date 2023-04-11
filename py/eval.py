'''
Script to evaluate model test results of Traffic Sign Dataset
'''

import pathmagic

import os
import gc
import torch
import logging
import argparse

import numpy as np
import pandas as pd
import torch.cuda as cuda

from config import cfg

from modules.model import build_model

from torchvision.transforms import ToPILImage
import torchvision.transforms as transforms

from modules.utils import (
    pkl, _init_logger, get_path, get_num_classes,
    count_samples, get_major_minor_classes
)

from modules.mltools import (
    predict, inv_norm, load_dataset, load_dataloaders,
    load_ckp, topk_samples, compute_observation, compute_topn_accuracy,
    compute_class_observations, compute_class_roc,
    compute_auc, compute_tpr, compute_fpr, get_random_samples
)

from modules.vis import (
    plot_config, plot_curves, plot_cm, plot_multiclass_auc_roc,
    plot_class_auc_roc, plot_classification, show_batch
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
        str(cfg.DATASET.IMAGE_SIZE) + ".pth"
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


def get_inferences(eval_type, samples, dataset_name):

    # Load dataset
    datasets = load_dataset(cfg)
    dataset = datasets["test"]

    # Load model
    model = build_model(cfg)

    # Load model weights
    train_path = get_path("train")
    model_name = cfg.DATASET.NAME.lower() + "-" + cfg.MODEL.NAME + "x" + \
        str(cfg.DATASET.IMAGE_SIZE) + ".pth"
    ckp_model = train_path + model_name

    ckp_cfg = {}
    ckp_cfg["cfg"] = cfg
    ckp_cfg["model_ckp"] = ckp_model
    ckp_cfg["model"] = model

    # Load weights
    model = load_ckp(ckp_cfg, mode=False)

    # Create svg filename
    res_path = get_path('results')
    png_name = res_path + cfg.DATASET.NAME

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
        plot_classification(sample, prediction, png_name + "_" + eval_type)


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

    # Setting pickle name
    pkl_name = cfg.DATASET.NAME + "_train_losses.pkl"
    pkl_file = train_path + pkl_name

    # Get losses to a dictionary
    train_metrics = {}
    train_metrics = pkl(pkl_file, train_metrics, False)

    # Save losses
    svg_file = res_path + cfg.DATASET.NAME + "_train_eval_losses.png"
    plot_curves(train_metrics, "loss", svg_file, debug=False)
    logger.info('Losses saved')

    # Save f1-scores
    svg_file = res_path + cfg.DATASET.NAME + "_train_eval_f1scores.png"
    plot_curves(train_metrics, "f1score", svg_file, debug=False)
    logger.info('F1scores saved')

    # Reading test results
    test_res = res_path + cfg.DATASET.NAME + "_test_res.pkl"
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
    svg_file = res_path + cfg.DATASET.NAME + "_cm.png"
    plot_cm(cfg.DATASET.NAME, test_cm, svg_file,
            cfg.DATASET.NUM_CLASSES, debug=False)
    logger.info('Confusion Matrix saved')

    # Getting Top-1/5 accuracy
    res_accs = top_accs(cfg.DATASET.NAME)

    # Save general results
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_top_accs_metrics.csv"
    res_accs.to_csv(csv_metrics)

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
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_generic_acc_res.csv"
    df_res.to_csv(csv_metrics)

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
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_gen_res_metrics.csv"
    df_res.to_csv(csv_metrics)

    # Get major, minor results
    top_samples = get_top_samples(cfg.DATASET.NAME)

    # Adding all class samples
    num_classes = get_num_classes(cfg.DATASET.NAME)
    class_ids = list(class_id for class_id in range(num_classes))
    top_samples["all"] = class_ids

    # Getting all general results for test set
    minor_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="all")

    # Save evaluation results
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_all_test_metrics.csv"
    minor_res.to_csv(csv_metrics)

    # Getting macro minor results
    minor_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="minor")

    # Save evaluation results
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_minor_test_metrics.csv"
    minor_res.to_csv(csv_metrics)

    # Getting macro major results
    major_res = get_macro_res(test_metrics["metrics"],
                              top_samples, eval_type="major")

    # Save evaluation results
    results_path = get_path("results")
    csv_metrics = results_path + cfg.DATASET.NAME + "_major_test_metrics.csv"
    major_res.to_csv(csv_metrics)
    # _logger.info('Adding evaluation results')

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
    get_inferences("minor", top_samples, cfg.DATASET.NAME)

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
    results_path = get_path("results")
    batch_name = results_path + cfg.DATASET.NAME
    show_batch(rand_samples, batch_name)

    """
    ### TODO: Need to check and fix

    # Get top 5 majority and minority class samples
    minor_samples, major_samples = topk_samples(cfg)

    # Get minor and major class ids
    minor_class_ids = list(minor_samples.keys())
    # major_class_ids = list(major_samples.keys())

    # TODO: Debugging
    test_metrics.get_cm_cases()

    gt_classes = []
    pred_classes = []
    prob_classes = []

    # For each class get gts, preds and probs
    for class_id in minor_class_ids:

        # Get indices for class
        idxs = list(np.where(np.array(test_metrics.gt_values) == class_id)[0])

        # Getting gt, pred and prob of specific class
        gt_class_values = [test_metrics.gt_values[idx] for idx in idxs]
        pred_class_values = [test_metrics.pred_values[idx] for idx in idxs]
        prob_class_values = [test_metrics.prob_values[idx] for idx in idxs]

        # Get idxs
        gt_classes += gt_class_values
        pred_classes += pred_class_values
        prob_classes += prob_class_values

    # Select random minor class
    minor_class_idx = random.randint(0, 4)
    minor_class_id = minor_class_ids[minor_class_idx]

    print(f'minor class id: {minor_class_id}')

    ### TODO: debugging with dummy data

    # Creating dummy data
    gts = random.choices([0, 1], k=10)
    preds = random.choices([0, 1], k=10)
    probs = [random.uniform(0, 1) for _ in range(10)]
    th_vec = np.arange(0.0, 1.05, 0.05)

    col_names = ['gt', 'pred', 'prob', 'th',
                 'tp', 'fp', 'tn', 'fn',
                 'tpr', 'fpr']

    df = pd.DataFrame(columns=col_names)

    obs = {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "tpr": 0,
        "fpr": 0
    }

    # Computing roc points
    roc_points = []
    for th in th_vec:

        for gt, pred, prob in zip(gts, preds, probs):

            # Compute observations
            obs = compute_observation(obs, 1, gt, pred, prob, th)

            # Getting true positive rate and false positive rate
            tpr = compute_tpr(obs["tp"], obs["fn"])
            fpr = compute_fpr(obs["fp"], obs["tn"])

            obs["tpr"] = tpr
            obs["fpr"] = fpr

            # Save data info
            data = [gt, pred, prob, th,
                    obs["tp"], obs["fp"], obs["fn"], obs["tn"],
                    obs["tpr"], obs["fpr"]]

            # print(data)

            # Append data
            # df = pd.DataFrame([data], columns=col_names)
            df = df.append(pd.DataFrame([data], columns=col_names),
                           ignore_index=True)

            # Adding roc points
            roc_points.append([fpr, tpr])

    print(df)

    # gt_classes = [1 if i == minor_class_id else 0 for i in gt_classes]
    # pred_classes = [1 if i == minor_class_id else 0 for i in pred_classes]

    # Getting roc points
    roc_points = compute_class_roc(minor_class_id, gt_classes,
                                   pred_classes, prob_classes)

    # Getting auc
    auc = compute_auc(roc_points)

    roc_points = np.asarray(roc_points)

    fprs = roc_points[:, 1]
    tprs = roc_points[:, 0]

    # Getting tprs and fprs
    # svg_file = res_path + cfg.DATASET.NAME + "_minor_multiclass_auroc.png"
    svg_file = res_path + cfg.DATASET.NAME + "_minor_class_" + \
        str(minor_class_id) + "_auroc.png"

    plot_class_auc_roc(tprs, fprs, auc, svg_file, debug=False)

    # data = {}
    # data["gt"] = test_metrics.gt_values
    # data["pred"] = test_metrics.pred_values
    # data["prob"] = test_metrics.prob_values

    # svg_file = res_path + cfg.DATASET.NAME + "_minor_multiclass_auroc.png"
    # plot_multiclass_auc_roc(minor_class_ids, data, thresholds,
    #                         svg_file, debug=False)
    """


#  Py script func
# def evaluation(args, _logger):
#
#     # Cleaning memory
#     gc.collect()
#     cuda.empty_cache()
#
#     # Dataset configuration
#     cfg.DATASET.NAME = args.dataset_name
#     cfg.DATASET.NUM_CLASSES = get_num_classes(cfg.DATASET.NAME)
#
#     # Getting results
#     get_results(cfg, _logger)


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

    parser.add_argument('--dataset_name', type=str, default='lisaC',
                        help='Specify dataset name')

    args = parser.parse_args()

    main(args)
