import pathmagic

import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# from modules.mltools import compute_class_roc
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


def plot_clear():
    plt.figure().clear()
    plt.close()
    plt.cla()
    plt.clf()


def generate_custom_color_palette(target_color, num_colors, opacity=1.0):
    """
    Generate a custom color palette with unique colors based on a single
    target color.

    Parameters:
        - target_color (str): The hexadecimal color code for the target color.
        - num_colors (int): The number of colors required in the palette.
        - opacity (float): Optional. The opacity value for the colors in
        the range [0, 1]. Default is 1.0.

    Returns:
        - palette (list): A list of unique colors.
    """

    # Convert the target color to RGB color
    rgb_target_color = mcolors.hex2color(target_color)

    # Convert RGB color to HSV
    hsv_target_color = mcolors.rgb_to_hsv(rgb_target_color)

    # Generate a range of hues based on the target color
    hues = np.linspace(hsv_target_color[0], hsv_target_color[0] + 1.0, num_colors, endpoint=False) % 1.0

    # Convert HSV colors to RGB
    rgb_colors = mcolors.hsv_to_rgb(np.column_stack([hues, np.full(num_colors, hsv_target_color[1]), np.full(num_colors, hsv_target_color[2])]))

    # Create an array of shape (num_colors, 4) to include alpha channel
    rgba_colors = np.column_stack([rgb_colors, np.full(num_colors, opacity)])

    # Convert RGB colors to hexadecimal format
    palette = [mcolors.rgb2hex(color) for color in rgba_colors]

    return palette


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


def plot_class_distribution(class_samples, base_color, fig_name):
    """
    Plots and visualizes the class distribution of the number of samples.

    Parameters:
    ----------
    class_samples: dictionary-like with each class
    as key and its count values
    labels : list, optional
        List of class labels, if provided, will be used as x-axis labels in
        the plot. Default is None.

    Returns:
    -------
    None
    """

    # Generating custom color pallete for the bars
    palette = generate_custom_color_palette(base_color, len(class_samples),
                                            opacity=1.0)

    # Plot the class distribution
    plt.bar(class_samples.keys(), class_samples.values(), color=palette)
    plt.xlabel('Class Labels')
    plt.ylabel('Number of Samples')

    # Plot red dashed line at y=100
    plt.axhline(y=100, color='red', linestyle='--')

    plt.draw()
    plt.savefig(fig_name + ".png", format='png', dpi=300)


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
        plt.savefig(fig_name + "-" + title_ + "-classification.png",
                    format='png', dpi=300)
    else:
        plt.show()

    plt.close()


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


def plot_class_auc_roc(roc_points, auc, fig_name):

    # Getting the tprs and fprs
    fprs = [roc_point[0] for roc_point in roc_points]
    tprs = [roc_point[1] for roc_point in roc_points]

    plt.plot(fprs, tprs, linestyle="--", marker='o', markersize=4,
             color='blue', lw=2, clip_on=False, label=None, alpha=1)
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.fill_between(fprs, tprs, alpha=0.2, lw=2, color='darkblue')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('AUC-ROC curve, AUC=%.4f' % auc)

    plt.draw()
    plt.savefig(fig_name + ".png", format='png', dpi=300)


def plot_multiclass_auc_roc(classes, data, thresholds, fig_name):

    colors = ["#f39c12", "#d35400", "#c0392b", "#16a085", "#27ae60"]
    markers = ["o", "*", "+", "x", "."]
    opacity = 1
    # opacity = 0.175
    # opacity = 0.2

    for i, class_id in enumerate(classes):

        # Getting marker
        marker_shape = markers[i]
        marker_color = colors[i]

        roc_points, auc = compute_class_roc(class_id,
                                            data["gt"],
                                            data["pred"],
                                            data["prob"],
                                            thresholds)

        # Create pivot
        pivot = pd.DataFrame(roc_points, columns=["x", "y"])
        pivot["thresholds"] = thresholds

        legend_ = str(class_id) + " vs Rest (AUC=%0.4f)" % (auc)

        plt.plot(
            pivot.x,
            pivot.y,
            marker=marker_shape,
            markersize=4,
            color=marker_color,
            clip_on=False,
            label=legend_,
            alpha=opacity,
        )

        # Changing alpha value in order to visualize other results
        opacity -= 0.1

    # Main diagonal
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)

    # Setting limits and labels
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')

    # Create handlers
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="lower right")

    # Drawing and saving
    plt.draw()
    plt.savefig(fig_name + ".png", format='png', dpi=300)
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
