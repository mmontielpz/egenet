import pathmagic

from config import map_class

import pandas as pd
import numpy as np

import scipy.stats as stats

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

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


def plot_clear():
    plt.figure().clear()
    plt.close()
    plt.cla()
    plt.clf()

# def generate_custom_color_palette(num_colors, saturation=0.5,
#                                   lightness=0.5, opacity=1.0):
#     """
#     Generate a custom color palette with unique colors.
#
#     Parameters:
#         - num_colors (int): The number of colors required in the palette.
#         - saturation (float): Optional. The saturation value for the colors in the range [0, 1]. Default is 0.5.
#         - lightness (float): Optional. The lightness value for the colors in the range [0, 1]. Default is 0.5.
#         - opacity (float): Optional. The opacity value for the colors in the range [0, 1]. Default is 1.0.
#
#     Returns:
#         - palette (list): A list of unique colors.
#     """
#     # Generate a list of evenly spaced hue values
#     hue_values = sns.color_palette("hls", num_colors)
#
#     # Convert the hue values to RGB colors
#     rgb_colors = sns.color_palette(hue_values, num_colors)
#
#     # Convert RGB colors to HSV colors
#     hsv_colors = mcolors.rgb_to_hsv(rgb_colors)
#
#     # Adjust saturation and lightness values
#     hsv_colors[:, 1] = saturation
#     hsv_colors[:, 2] = lightness
#
#     # Create an array of shape (num_colors, 4) to include alpha channel
#     rgba_colors = mcolors.hsv_to_rgb(hsv_colors)
#     rgba_colors = np.column_stack([rgba_colors, np.full(num_colors, opacity)])
#
#     # Convert RGB colors to hexadecimal format
#     palette = [mcolors.rgb2hex(color) for color in rgba_colors]
#
#     return palette

# BETTER
# def generate_custom_color_palette(num_colors, opacity=1.0,
#                                   base_color="#2ecc71"):
#     """
#     Generate a custom color palette with unique colors based on a
#     specific base color.
#
#     Parameters:
#         - num_colors (int): The number of colors required in the palette.
#         - opacity (float): Optional. The opacity value for the colors in
#         the range [0, 1].
#         Default is 1.0.
#         - base_color (str): Optional. The hexadecimal color code for the
#         base color of the palette. Default is "#2ecc71".
#
#     Returns:
#         - palette (list): A list of unique colors.
#     """
#     # Convert the base color to RGB color
#     rgb_base_color = mcolors.hex2color(base_color)
#
#     # Convert the RGB color to HSV color
#     hsv_base_color = mcolors.rgb_to_hsv([rgb_base_color])
#
#     # Extract hue, saturation, and value from the HSV color
#     hue, saturation, value = hsv_base_color[0]
#
#     # Generate a list of evenly spaced hue values around the base hue value
#     hue_values = np.linspace(hue-0.2, hue+0.2, num_colors)
#
#     # Convert the hue values to RGB colors
#     hsv_colors = np.column_stack([hue_values, np.full(num_colors, saturation), np.full(num_colors, value)])
#     rgb_colors = mcolors.hsv_to_rgb(hsv_colors)
#
#     # Create an array of shape (num_colors, 4) to include alpha channel
#     rgba_colors = np.column_stack([rgb_colors, np.full(num_colors, opacity)])
#
#     # Convert RGB colors to hexadecimal format
#     palette = [mcolors.rgb2hex(color) for color in rgba_colors]
#
#     return palette


# def generate_custom_color_palette(num_colors, opacity=1.0, base_color="#2ecc71"):
#     """
#     Generate a custom color palette with unique colors based on a
#     specific base color.
#
#     Parameters:
#         - num_colors (int): The number of colors required in the palette.
#         - opacity (float): Optional. The opacity value for the colors in
#         the range [0, 1].
#         Default is 1.0.
#         - base_color (str): Optional. The hexadecimal color code for the
#         base color of the palette. Default is "#2ecc71".
#
#     Returns:
#         - palette (list): A list of unique colors.
#     """
#     # Convert the base color to RGB color
#     rgb_base_color = mcolors.hex2color(base_color)
#
#     # Convert the RGB color to HSV color
#     hsv_base_color = mcolors.rgb_to_hsv([rgb_base_color])
#
#     # Extract hue, saturation, and value from the HSV color
#     hue, saturation, value = hsv_base_color[0]
#
#     # Reduce the brightness or lightness by multiplying the value by a factor
#     # less than 1
#     # Change this value to adjust the brightness
#     brightness_factor = 0.5
#     value *= brightness_factor
#
#     # Generate a list of evenly spaced hue values around the base hue value
#     hue_values = np.linspace(hue - 0.2, hue + 0.2, num_colors)
#
#     # Convert the hue values to RGB colors
#     hsv_colors = np.column_stack([hue_values, np.full(num_colors, saturation), np.full(num_colors, value)])
#     rgb_colors = mcolors.hsv_to_rgb(hsv_colors)
#
#     # Create an array of shape (num_colors, 4) to include alpha channel
#     rgba_colors = np.column_stack([rgb_colors, np.full(num_colors, opacity)])
#
#     # Convert RGB colors to hexadecimal format
#     palette = [mcolors.rgb2hex(color) for color in rgba_colors]
#
#     return palette


# def generate_custom_color_palette(num_colors, opacity=1.0, base_color="#2ecc71"):
#     """
#     Generate a custom color palette with unique colors based on a
#     specific base color.
#
#     Parameters:
#         - num_colors (int): The number of colors required in the palette.
#         - opacity (float): Optional. The opacity value for the colors in
#         the range [0, 1]. Default is 1.0.
#         - base_color (str): Optional. The hexadecimal color code for the
#         base color of the palette. Default is "#2ecc71".
#
#     Returns:
#         - palette (list): A list of unique colors.
#     """
#
#     # Convert the base color to RGB color
#     rgb_base_color = mcolors.hex2color(base_color)
#
#     # Extract the HSV values from the base color
#     hsv_base_color = mcolors.rgb_to_hsv([rgb_base_color])
#     hue, saturation, value = hsv_base_color[0]
#
#     # Calculate the step size for changing saturation and value
#     saturation_step = 1 / (num_colors - 1)
#     value_step = 1 / (num_colors - 1)
#
#     # Generate a list of colors based on modified saturation and value
#     hsv_colors = [(hue, saturation + i * saturation_step, value + i * value_step) for i in range(num_colors)]
#     # Scale saturation and value to 0-1 range
#     hsv_colors = [(h, s, v) if s <= 1 else (h, 1, v) for h, s, v in hsv_colors]
#     hsv_colors = [(h, s, v) if v <= 1 else (h, s, 1) for h, s, v in hsv_colors]
#     rgb_colors = mcolors.hsv_to_rgb(hsv_colors)
#
#     # Create an array of shape (num_colors, 4) to include alpha channel
#     rgba_colors = np.column_stack([rgb_colors, np.full(num_colors, opacity)])
#
#     # Convert RGB colors to hexadecimal format
#     palette = [mcolors.rgb2hex(color) for color in rgba_colors]
#
#     return palette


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
    # print(palette)

    # Plot the class distribution
    plt.bar(class_samples.keys(), class_samples.values(), color=palette)
    plt.xlabel('Class Labels')
    plt.ylabel('Number of Samples')
    plt.title('Class Distribution')

    plt.draw()
    plt.savefig(fig_name + ".png", format='png', dpi=300)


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
