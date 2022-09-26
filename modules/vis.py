import pathmagic

import math

import seaborn as sns
import matplotlib.pyplot as plt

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

        # Add im show
        ax.imshow(x)

    # Show Batch
    plt.show()
