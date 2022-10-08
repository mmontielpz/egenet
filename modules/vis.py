import pathmagic

import math
import numpy as np

import scipy.stats as stats

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from modules.utils import map_classes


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
            'figure.figsize': [8, 8],
            'figure.dpi': 96
        }

    # Update rcPrams
    plt.rcParams.update(plot_cfg)


def show_sample(img, label, ax=None):

    if not ax:
        fig, ax = plt.subplots()

    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(label)

    ax.imshow(img)

    plt.show()


def show_batch(n_samples, samples, ax=None):

    # Get nrows and ncols
    n_elements = int(math.sqrt(n_samples))

    # Check if n_elements are odd or even
    if not (n_elements % 2) == 0:
        raise ValueError("{n_samples} is not odd number")

    if not samples:
        raise ValueError("{samples} is empty")

    if not ax:
        fig, axes = plt.subplots(nrows=n_elements, ncols=n_elements)

    for ax, sample in zip(axes.flat, samples):

        # Get img and label of sample
        x, y = sample

        # Configure axes
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(y)

        # Add img show
        ax.imshow(x)

    # Show Batch
    plt.show()


def plot_class_dist(dataset_name, class_samples, bar_w=0.75, ax=None):

    if len(class_samples) == 0:
        raise ValueError("Empty class samples")

    if not ax:
        fig, ax = plt.subplots()

    fig_title = 'Total classes and samples'
    x_label = 'Classes'
    y_label = 'Number of samples'

    # Getting class keys
    class_ids = list(class_samples.keys())
    num_samples = list(class_samples.values())

    # Convert class ids to class names
    class_names = [map_classes(dataset_name, "id", class_id) for class_id in class_ids]

    ax.bar(class_ids, num_samples, align='center', width=bar_w)

    # Set configuration
    ax.xaxis.labelpad = 25
    ax.set_title(fig_title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks(range(len(class_ids)))
    ax.set_xticklabels(class_names, rotation='vertical')

    ax.plot()
    plt.show()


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
    class_major_names = [map_classes(dataset_name, "id", class_id) for class_id in class_major_ids]

    # Getting major samples
    class_major_samples = list(major_samples.values())

    # Getting minority class items
    class_minor_ids = list(minor_samples.keys())

    # Convert class ids to class names
    class_minor_names = [map_classes(dataset_name, "id", class_id) for class_id in class_minor_ids]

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






def plot_losses(losses, fig_name, debug=True):

    fig, axes = plt.subplots()

    train_losses = losses["train_losses"]
    train_accs = losses["train_accs"]

    valid_losses = losses["valid_losses"]
    valid_accs = losses["valid_accs"]

    train_loss = train_losses[-1]
    train_loss = float(train_loss)
    train_loss = round(train_loss, 4)

    train_acc = train_accs[-1]
    train_acc = float(train_acc)
    train_acc = round(train_acc, 4)

    valid_loss = valid_losses[-1]
    valid_loss = float(valid_loss)
    valid_loss = round(valid_loss, 4)

    valid_acc = valid_accs[-1]
    valid_acc = float(valid_acc)
    valid_acc = round(valid_acc, 4)

    epochs = [epoch for epoch in range(1, len(train_losses) + 1)]

    plt.plot(epochs, train_losses, label='Train loss = ' + str(train_loss))
    plt.plot(epochs, train_accs, label='Train acc = ' + str(train_acc))

    plt.plot(epochs, valid_losses, label='Valid loss = ' + str(valid_loss))
    plt.plot(epochs, valid_accs, label='Valid acc = ' + str(valid_acc))

    plt.grid(True)
    plt.xlabel('Epoch')
    plt.ylabel('Loss/Accuracy')
    plt.title('Train and Eval losses and accuracies')
    plt.legend(loc="upper right")

    if debug:
        plt.show()

    plt.draw()
    plt.savefig(fig_name, format='svg', dpi=300)
    plt.close(fig)


def plot_classification(sample, prediction):

    # Sets up our plot
    plt.figure()
    ax = plt.subplot(2, 1, 1)

    # Get sample
    img, title_ = sample

    # Plot flower
    plt.title(title_)
    ax.imshow(img)

    # Make prediction
    top_probs, top_labels, top_classes = prediction
    # top_probs = top_probs[0].detach().numpy()
    top_probs = top_probs[0].cpu().numpy()

    # Plot bar chart
    plt.subplot(2, 1, 2)
    sns.barplot(x=top_probs, y=top_classes, color=sns.color_palette()[0])
    plt.show()

    print(top_probs, top_labels, top_classes)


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
