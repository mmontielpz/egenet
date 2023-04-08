import pathmagic

from config import map_class

import numpy as np

import scipy.stats as stats

import seaborn as sns
import matplotlib.pyplot as plt

from modules.mltools import compute_class_roc
from modules.utils import check_img, add_newline

assert pathmagic


def plot_config(plot_cfg=None):
    """
    Function to set plotting configuration
    """

    sns.set_theme()
    sns.despine()
    sns.set_context("paper")
    plt.tight_layout()

    # For check params
    # print(plt.rcParams.keys())

    if not plot_cfg:
        # Set default configuration

        plot_cfg = {
            # 'backend': 'wxAgg',
            'font.family': "sans-serif",
            'font.weight': "normal",
            'axes.labelweight': "normal",
            'lines.markersize': 2,
            'axes.labelsize': 12,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 10,
            'legend.title_fontsize': 10,
            'text.usetex': True,
            'figure.figsize': [20, 20],
            'figure.dpi': 96
        }

    # Update rcPrams
    plt.rcParams.update(plot_cfg)


def show_noise(orig_img, noise_img, label=None, ax=None):

    if not ax:
        fig, ax = plt.subplots(nrows=1, ncols=2)

    ax[0].grid(False)
    ax[1].grid(False)

    ax[0].set_xticks([])
    ax[1].set_yticks([])

    ax[0].set_xlabel("Original")
    ax[1].set_xlabel(label)

    ax[0].imshow(orig_img)
    ax[1].imshow(noise_img)

    plt.show()


# TODO: Need to validate number of samples (work with less than 12)
def show_batch(samples, fig_name=None, ax=None):

    # fig, ax = plt.subplots(nrows=4, ncols=3, figsize=(10, 10))
    fig, ax = plt.subplots(nrows=4, ncols=3)

    idx = 0
    for j in range(4):
        for k in range(3):

            # Get img and label of sample
            x, _ = samples[idx]

            ax[j][k].imshow(x)
            ax[j][k].axis('off')

            idx += 1

    # Reduce the space between subplots
    plt.subplots_adjust(wspace=0.025, hspace=0.1)

    # Save img
    if fig_name:
        fig_name = str(fig_name)
        plt.savefig(fig_name + "_batch.png", format='png', dpi=300)
    else:
        # Show Batch
        plt.show()

    plt.close()


def plot_class_dist(dataset_name, class_samples, bar_w=0.75, fig_name=None):

    if len(class_samples) == 0:
        raise ValueError("Empty class samples")

    fig, ax = plt.subplots()

    fig_title = 'Total classes and samples'
    x_label = 'Classes'
    y_label = 'Number of samples'

    # Getting class keys
    class_ids = list(class_samples.keys())
    num_samples = list(class_samples.values())

    # Convert class ids to class names
    class_names = [map_class(dataset_name, "id", class_id) for class_id in class_ids]

    ax.bar(class_ids, num_samples, align='center', width=bar_w)

    # Set configuration
    ax.xaxis.labelpad = 25
    ax.set_title(fig_title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks(range(len(class_ids)))
    ax.set_xticklabels(class_names, rotation='vertical')

    if fig_name:
        # plt.savefig(fig_name, format='svg', dpi=300)
        plt.savefig(fig_name, format='png', dpi=300)

    else:
        plt.show()

    plt.close(fig)


def plot_minor_major_classes(dataset_name, samples, bar_w=0.75, ax=None):

    if len(samples) == 0:
        raise ValueError("Empty samples")

    if not ax:
        fig, ax = plt.subplots()

    fig_title = 'Majority and Minority classes'
    x_label = 'Classes'
    y_label = 'Number of samples'

    # Extract minor and major classes
    minor_samples = samples["minor"]
    major_samples = samples["major"]

    # Getting majority class items
    class_major_ids = list(major_samples.keys())

    # Convert class ids to class names
    class_major_names = [map_class(dataset_name, "id", class_id) for class_id in class_major_ids]

    # Getting major samples
    class_major_samples = list(major_samples.values())

    # Getting minority class items
    class_minor_ids = list(minor_samples.keys())

    # Convert class ids to class names
    class_minor_names = [map_class(dataset_name, "id", class_id) for class_id in class_minor_ids]

    # Getting minor samples
    class_minor_samples = list(minor_samples.values())

    # Setting majority and minority classes to bars
    ax.bar(class_minor_names, class_minor_samples, align='center', width=bar_w)
    ax.bar(class_major_names, class_major_samples, align='center', width=bar_w)

    # Set configuration
    type_classes = ['minority class', 'majority class']
    ax.legend(type_classes, loc=2)
    ax.xaxis.labelpad = 25
    ax.set_title(fig_title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks(range(len(class_minor_ids + class_major_ids)))
    ax.set_xticklabels(list(class_minor_names + class_major_names),
                       rotation='vertical')
    ax.plot()
    plt.show()


def plot_curves(data, curve_type, fig_name, debug=True):

    fig, axes = plt.subplots()

    if curve_type.lower() == "loss":
        data_key = "losses"
        y_label = "Loss"
        title_ = "Losses"
        loc_pos = 'upper right'

    elif curve_type.lower() == "f1score":
        data_key = "f1scores"
        y_label = "F1-score"
        title_ = "F1-scores"
        loc_pos = 'lower right'

    train_curve = data["train_" + data_key]
    valid_curve = data["valid_" + data_key]

    train_last = train_curve[-1]
    train_last = float(train_last)
    train_last = round(train_last, 4)

    valid_last = valid_curve[-1]
    valid_last = float(valid_last)
    valid_last = round(valid_last, 4)

    epochs = [epoch for epoch in range(1, len(train_curve) + 1)]

    plt.plot(epochs, train_curve, label='Train ' + y_label + ' = ' + str(train_last))
    plt.plot(epochs, valid_curve, label='Valid ' + y_label + ' = ' + str(valid_last))

    plt.grid(True)
    plt.xlabel('Epoch')
    plt.ylabel(y_label)
    plt.title('Train and Validation ' + title_)
    plt.legend(loc=loc_pos)

    if fig_name:
        plt.savefig(fig_name, format='png', dpi=300)

    if debug:
        plt.show()

    plt.close(fig)


def plot_classification(sample, prediction, fig_name, latex=False):

    # Sets up our plot
    plt.figure()
    ax = plt.subplot(2, 1, 1)

    # Get sample
    img, title_ = sample

    # Convert img tensor to numpy array
    img = np.array(img).astype(np.float32)

    # Plot img
    plt.title(title_, size=24)

    # Hide grid lines
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.imshow(img)

    # Get prediction info
    top_probs, top_labels, top_classes = prediction
    top_probs = top_probs[0].cpu().numpy()

    # Convert the probabilities to percentages
    top_probs = [round(p * 100, 2) for p in top_probs]

    # Plot bar chart
    plt.subplot(2, 1, 2)
    ax = sns.barplot(x=top_probs, y=top_classes, color=sns.color_palette()[0])

    # List of tick labels
    if latex:
        y_tick_labels = [class_name + "\n(" + str(p) + "\%)" for p, class_name in zip(top_probs, top_classes)]
    else:
        y_tick_labels = [class_name + "\n(" + str(p) + "%)" for p, class_name in zip(top_probs, top_classes)]

    # Set the y-axis ticks to display percentages
    ax.set_yticklabels(y_tick_labels)

    # Set the y-axis label to indicate the probabilities are percentages
    if latex:
        ax.set_xlabel('Class Probability (\%)')
    else:
        ax.set_xlabel('Class Probability (%)')

    title_ = title_.replace(" ", "")
    title_ = title_.replace("/", "")

    # Save img
    if fig_name:
        fig_name = str(fig_name)
        plt.savefig(fig_name + "_" + title_ + "_classification.png",
                    format='png', dpi=300)
    else:
        plt.show()

    plt.close()


def plot_pdf(data, column_name):

    # Calculate mean and stdev of data
    data_mean = np.mean(data[column_name])
    data_std = np.std(data[column_name])

    # Calculating probability density function (PDF)
    pdf = stats.norm.pdf(data[column_name].sort_values(), data_mean, data_std)

    # Plotting
    ax = sns.histplot(data[column_name],
                      kde=False, stat='density', label='samples')

    ax.plot(data[column_name].sort_values(), pdf, 'r', lw=2, label='pdf')
    ax.legend(labels=["pdf", "samples"])


def plot_hist_sets(sets):

    fig, axes = plt.subplots()

    # Get datasets
    train_set = sets["train"]
    valid_set = sets["valid"]
    test_set = sets["test"]

    # Set label names
    names = ['train', 'valid', 'test']

    plt.hist([train_set, valid_set, test_set], bins=13, label=names)

    plt.grid(True)
    plt.legend()
    plt.xlabel('Classes')
    plt.ylabel('Number of samples')
    plt.title('Distributions of data sets')
    plt.legend(loc="upper right")
    # plt.savefig(fig_name, format='svg', dpi=300)
    # plt.close(fig)


def plot_cm(dataset_name, cm, fig_name, num_classes, debug=True):

    if dataset_name.lower() == "lisac":
        font_size = 5
        scale_base = 0.05
    elif dataset_name.lower() == "gtsrb":
        font_size = 2.5
        scale_base = 0.015
    else:
        raise ValueError(f"The dataset name: {dataset_name} doesn't exists!")

    # Get font scale
    scale_ratio = num_classes * scale_base
    scale_ratio = round(scale_ratio, 2)

    sns.set(font_scale=scale_ratio)

    # Create heatmap
    ax = sns.heatmap(
        cm,
        annot=True,
        cmap="Blues",
        fmt="d",
        square=True,
        linewidths=0.5,
        annot_kws={"fontsize": font_size,
                   "fontweight": "normal", "fontfamily": "sans-serif"}
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=360)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90)

    if fig_name:
        plt.savefig(fig_name, format='png', dpi=300)

    if debug:
        plt.show()

    plt.close()


def plot_class_auc_roc(tprs, fprs, auc, fig_name, debug=True):

    plt.plot(tprs, fprs, marker='*', color='darkorange',
             lw=2, clip_on=False)

    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('AUROC curve, AUC=%.4f' % auc)

    if fig_name:
        plt.savefig(fig_name, format='png', dpi=300)

    if debug:
        plt.show()

    plt.close()


def plot_multiclass_auc_roc(class_ids, data, thresholds,
                            fig_name, debug=True):

    colors = ["#f39c12", "#d35400", "#c0392b", "#16a085", "#27ae60"]
    markers = ["o", "*", "+", "x", "."]

    for i in range(len(class_ids)):

        # Getting class id and marker
        class_id = class_ids[i]
        marker_shape = markers[i]
        marker_color = colors[i]

        roc_points, auc = compute_class_roc(class_id,
                                            data["gt"],
                                            data["pred"],
                                            data["prob"],
                                            thresholds)
        fprs = []
        tprs = []

        for roc_point in roc_points:
            fpr, tpr = roc_point
            fprs.append(fpr)
            tprs.append(tpr)

        legend_ = str(class_id) + " vs Rest (AUC=%0.4f)" % (auc)
        plt.plot(
            fprs,
            tprs,
            marker=marker_shape,
            markersize=4,
            color=marker_color,
            clip_on=False,
            label=legend_
        )
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="lower right")

    if fig_name:
        plt.savefig(fig_name, format='png', dpi=300)

    if debug:
        plt.show()

    plt.close()


def show_sample(img, label):

    # Create axes
    ax = plt.gca()

    # Hide grid lines
    ax.grid(False)

    # Hide axes ticks
    ax.set_xticks([])
    ax.set_yticks([])

    # Check label len
    label = add_newline(label)

    # Setting (label) class name
    ax.set_xlabel(label)

    # Display the image
    ax.imshow(img)

    # Show figure
    plt.show()


def show_img(img):

    # Create axes
    ax = plt.gca()

    # Change origin of axes
    ax.invert_yaxis()

    # Validate img
    if not isinstance(img, type(np.array)):
        # Check img
        img = check_img(img)

    # Display the image
    ax.imshow(img)

    return ax
