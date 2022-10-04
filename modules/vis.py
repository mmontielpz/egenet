import pathmagic

import math
import numpy as np

import scipy.stats as stats

import seaborn as sns
import matplotlib.pyplot as plt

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
    class_names = [map_classes(dataset_name, class_id) for class_id in class_ids]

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


def plot_losses(losses, fig_name, mode=True, debug=True):

    fig, axes = plt.subplots()

    # Train
    if mode:
        train_losses = losses["train_losses"]
        valid_losses = losses["valid_losses"]

        train_loss = train_losses[-1]
        train_loss = float(train_loss)
        train_loss = round(train_loss, 4)

        valid_loss = valid_losses[-1]
        valid_loss = float(valid_loss)
        valid_loss = round(valid_loss, 4)

    epochs = [epoch for epoch in range(1, len(train_losses) + 1)]

    plt.plot(epochs, train_losses, label='Train loss = ' + str(train_loss))
    plt.plot(epochs, valid_losses, label='Valid loss = ' + str(valid_loss))

    plt.grid(True)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train and Eval losses')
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
