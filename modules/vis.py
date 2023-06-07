import pathmagic

import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

from config import map_gtsrb_class_by_name
from config import map_lisa_class_by_name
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
        plt.savefig(fig_name + "-batch.svg", format='svg', dpi=300)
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

    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 20

    # Plot the class distribution
    plt.figure(figsize=(fig_size_w, fig_size_h))
    plt.bar(class_samples.keys(), class_samples.values(), color=palette)
    plt.xlabel('Class Labels', fontsize=font_size)
    plt.ylabel('Number of Samples', fontsize=font_size)

    plt.tick_params(axis='both', which='major',
                    labelsize=label_size, size=12, pad=16)
    plt.grid(True)

    # Plot red dashed line at y=100
    plt.axhline(y=100, color='red', linestyle='--')

    plt.draw()
    plt.savefig(fig_name + ".svg", format='svg', dpi=300)


def plot_curves(data, curve_type, fig_name, debug=True):
    fig, axes = plt.subplots()

    if curve_type.lower() == "loss":
        data_key = "losses"
        y_label = "Loss"
        loc_pos = 'upper right'

        train_color = "#0652DD"
        valid_color = "#FFA801"

        # Getting train and valid curve values
        train_curve = data["train_" + data_key]
        valid_curve = data["valid_" + data_key]

        train_last = f"{train_curve[-1]:.4e}"
        valid_last = f"{valid_curve[-1]:.4e}"

    elif curve_type.lower() == "f1score":
        data_key = "f1scores"
        y_label = "F1-score"
        loc_pos = 'lower right'

        train_color = "#800080"
        valid_color = "#B8860B"

        # Getting train and valid curve values
        train_curve = data["train_" + data_key]
        valid_curve = data["valid_" + data_key]

        train_last = round(float(train_curve[-1]), 4)
        valid_last = round(float(valid_curve[-1]), 4)

    epochs = range(1, len(train_curve) + 1)

    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 20
    legend_size = 22

    # Plot the class distribution
    plt.figure(figsize=(fig_size_w, fig_size_h))

    # Plotting train curve
    plt.plot(epochs, train_curve,
             label='Train ' + y_label + ' = ' + str(train_last),
             color=train_color, marker='o', markersize=4)

    # Plotting valid curve
    plt.plot(epochs, valid_curve,
             label='Valid ' + y_label + ' = ' + str(valid_last),
             color=valid_color, marker='o', markersize=4)

    plt.grid(True)

    plt.tick_params(axis='both', which='major',
                    labelsize=label_size, size=12, pad=16)

    plt.xlabel('Epoch', fontsize=font_size)
    plt.ylabel(y_label, fontsize=font_size)
    plt.legend(loc=loc_pos, fontsize=legend_size)
    plt.tight_layout()  # Improves spacing between subplots

    if fig_name:
        plt.savefig(fig_name, format='svg', dpi=300)

    if debug:
        plt.show()

    plt.close(fig)


def plot_classification(dataset_name, sample, prediction, fig_name):
    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 20

    # Plot the class distribution
    # plt.xlabel('Class Labels', fontsize=font_size)
    # plt.ylabel('Number of Samples', fontsize=font_size)

    # plt.tick_params(axis='both', which='major', labelsize=label_size, size=12, pad=16)

    # Sets up our plot
    fig, ax = plt.subplots(1, 2, figsize=(fig_size_w, fig_size_h),
                           gridspec_kw={'wspace': 0.5})

    # Get sample
    img, title_ = sample

    # Map class id
    if dataset_name.lower() == "gtsrb":
        class_id = map_gtsrb_class_by_name[title_]
    elif dataset_name.lower() == "lisac":
        class_id = map_lisa_class_by_name[title_]
    else:
        raise ValueError(f'[ERROR] Not valid name of dataset: {dataset_name}')

    # Convert img tensor to numpy array
    img = np.array(img).astype(np.float32)

    # Create a subplot for img
    ax[0].imshow(img)
    ax[0].set_title(f'Class Id: {class_id}', size=32)
    ax[0].axis('off')

    # Get prediction info
    top_probs, top_labels, top_classes = prediction
    top_probs = top_probs[0].cpu().numpy()

    # Convert probabilities to 0-100 range
    top_probs = [round(p * 100, 2) for p in top_probs]

    # Formatting top labels
    top_labels = [f'Class {label}' for label in top_labels]

    # Create a subplot for horizontal bar
    ax[1].barh(np.arange(1, len(top_probs) + 1, 1), top_probs, color="#FFA801", height=0.25)
    ax[1].set_yticks(np.arange(1, len(top_labels) + 1, 1))

    # Remove grid lines for the first and last ticks
    ax[1].xaxis.grid(True, which='both',
                     color='blue', linestyle='--', linewidth=2)
    ax[1].xaxis.grid(True, which='major',
                     color='blue', linestyle='--', linewidth=2)
    ax[1].xaxis.grid(True, which='minor',
                     color='blue', linestyle='--', linewidth=2)

    # Hide the ticks on the left and right sides
    ax[1].tick_params(axis='x', left=False, right=False)

    # Hide the ticks on the left and right sides
    ax[1].tick_params(axis='x', left=False, right=False)

    # Hide the grid lines for the first and last ticks
    ax[1].xaxis.set_tick_params(size=0)

    # Add probs to labels
    top_labels = [f'{label}\n({prob}%)' for label, prob in zip(top_labels, top_probs)]
    ax[1].set_yticklabels(top_labels, fontsize=font_size)

    # Set x-axis labels as percentages
    ax[1].xaxis.set_major_formatter(ticker.PercentFormatter())

    # Increase font size of y-axis labels
    ax[1].tick_params(axis='y', labelsize=font_size)

    # Increase font size of x-axis tick labels
    ax[1].tick_params(axis='x', labelsize=font_size)

    # Save img
    if fig_name:
        fig_name = str(fig_name)

        # Clean title
        title_ = title_.replace(" ", "").replace("(", "").replace(")", "").replace("/", "").lower()

        plt.savefig(f'{fig_name}-{title_}-classification.svg', format='svg', dpi=300)
    else:
        plt.show()

    plt.close(fig)





def plot_cm(dataset_name, cm, fig_name, num_classes, debug=False):
    font_size = 24
    fig_size_w = 16
    fig_size_h = 16
    label_size = 18
    tick_spacing = 1
    cell_spacing = 0.1

    # Scale the values in the confusion matrix
    scaled_cm = cm / np.sum(cm, axis=1, keepdims=True)

    # Invert the main diagonal results
    # scaled_cm = np.flipud(np.fliplr(scaled_cm))

    # Create a colormap with brightness colors
    # Create the colormap
    cmap = 'magma'
    # cmap = mcolors.LinearSegmentedColormap.from_list(
    #     'BrightColors', ['#ffffcc', '#ffcc00', '#ff6600', '#ff0000'])

    # Create the plot
    fig, ax = plt.subplots(figsize=(fig_size_w, fig_size_h))

    extent = [
        -cell_spacing, num_classes + cell_spacing,
        -cell_spacing, num_classes + cell_spacing
    ]

    # Create black background
    plt.fill_between(
        [extent[0], extent[1]], extent[2], extent[3],
        color='black'
    )

    for i in range(num_classes):
        for j in range(num_classes):
            value = scaled_cm[i, j]
            color = plt.cm.get_cmap(cmap)(value)
            # color = cmap(value)
            plt.fill_between(
                [j, j + 1], num_classes - i - 1, num_classes - i,
                color=color
            )

    plt.xlabel("Predicted Class", fontsize=font_size)
    plt.ylabel("Actual Class", fontsize=font_size)

    plt.tick_params(axis='both', which='both', labelsize=label_size, pad=8)

    plt.xticks(np.arange(num_classes) + 0.5)
    plt.yticks(np.arange(num_classes) + 0.5)
    plt.gca().set_xticklabels(range(1, num_classes + 1), fontsize=font_size)
    plt.gca().set_yticklabels(range(1, num_classes + 1), fontsize=font_size)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(range(num_classes),
                       fontsize=font_size - 4, rotation=90)
    ax.set_yticklabels(range(num_classes), fontsize=font_size - 4)

    plt.gca().xaxis.set_major_locator(plt.MultipleLocator(tick_spacing))
    plt.gca().yaxis.set_major_locator(plt.MultipleLocator(tick_spacing))

    # Create a dummy image for colorbar creation
    img = plt.imshow(scaled_cm, cmap=cmap, extent=extent)
    cbar = plt.colorbar(img, fraction=0.046, pad=0.04)

    # Set black grid
    # plt.grid(color='white', linewidth=1)
    plt.grid(color='white', linewidth=0.10)

    # Set white background for the cells
    ax = plt.gca()
    ax.set_facecolor('white')
    ax.set_xlim(-cell_spacing, num_classes + cell_spacing)
    ax.set_ylim(-cell_spacing, num_classes + cell_spacing)

    # Increase the font size of the colorbar tick labels
    cbar.ax.tick_params(labelsize=font_size)

    if fig_name:
        plt.savefig(fig_name, format='svg', dpi=300)

    if debug:
        plt.show()

    plt.close()



def plot_class_auc_roc(tprs, fprs, auc, fig_name):
    plt.figure()

    plt.plot(fprs, tprs, linestyle="--", marker='o', markersize=2,
             color='blue', lw=1, clip_on=False, label=None, alpha=1)
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)
    plt.fill_between(fprs, tprs, alpha=0.2, lw=1, color='darkblue')

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'AUC-ROC curve, AUC={auc:.4f}')

    plt.tight_layout()
    plt.savefig(f'{fig_name}.svg', format='svg', dpi=300)
    plt.close()


def plot_multiclass_auc_roc(tprs, fprs, aucs, fig_name, class_names):
    plt.figure()

    for i in range(len(class_names)):
        plt.plot(fprs[i], tprs[i], linestyle="--", marker='o', markersize=2,
                 lw=1, clip_on=False, label=f'{class_names[i]} (AUC={aucs[i]:.4f})')

    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multiclass AUROC Curve')

    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f'{fig_name}.svg', format='svg', dpi=300)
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
