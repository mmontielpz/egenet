import pathmagic

from config import map_class

import torch
import math
import numpy as np

import scipy.stats as stats

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from torchvision import ops
from modules.mltools import compute_class_roc

from modules.utils import check_img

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


def plot_class_dist(fig_name, dataset_name, class_samples, bar_w=0.75):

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


def plot_classification(sample, prediction, fig_name):

    # Sets up our plot
    # plt.figure(figsize=(15, 10))
    plt.figure()
    ax = plt.subplot(2, 1, 1)

    # Get sample
    img, title_ = sample

    # Convert img tensor to numpy array
    img = np.array(img).astype(np.float32)

    # Plot img
    plt.title(title_, size=24)
    ax.imshow(img)

    # Get prediction info
    top_probs, top_labels, top_classes = prediction
    top_probs = top_probs[0].cpu().numpy()

    print(top_probs)

    # Plot bar chart
    plt.subplot(2, 1, 2)
    sns.barplot(x=top_probs, y=top_classes, color=sns.color_palette()[0])

    # Get figure
    # fig = ax.get_figure()

    title_ = title_.replace(" ", "")
    title_ = title_.replace("/", "")

    # Save img
    if fig_name:
        fig_name = str(fig_name )
        plt.savefig(fig_name + "_" + title_ + "_classification.png", format='png', dpi=300)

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


def plot_cm(cm, fig_name, num_classes, debug=True):

    # Get font scale
    scale_ratio = num_classes * 0.010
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
        annot_kws={"fontsize": 3.5, "fontweight": "normal", "fontfamily": "sans-serif"}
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


def plot_class_roc_auc(tpr, fpr,  auc, fig_name, debug=True):

    # plt.plot(tpr, fpr, linestyle='--', marker='o', color='darkorange', lw = 2, label='ROC curve', clip_on=False)
    plt.plot(tpr, fpr, linestyle='--', marker='o', color='darkorange', lw = 2, clip_on=False)

    plt.plot([0, 1], [0, 1], color='navy', linestyle='--', label=None)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('AUROC curve, AUC=%.4f' % auc)
    # plt.legend(loc="lower right")

    if debug:
        plt.show()

    plt.draw()
    if fig_name:
        # plt.savefig(fig_name, format='svg', dpi=300)
        plt.savefig(fig_name, format='png', dpi=300)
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


def create_corner_rect(ax, bb, color):
    bb = np.array(bb, dtype=np.float32)
    return patches.Rectangle((bb[0], bb[1]), bb[2]-bb[0], bb[3]-bb[1],
                              color=color, fill=False, lw=1)


def create_center_point(ax, bb, color):
    bb = np.array(bb, dtype=np.float32)
    print(bb)
    xc = int((bb[0] + bb[2]) // 2)
    yc = int((bb[1] + bb[3]) // 2)
    print()
    print(f'xc: {xc}')
    print(f'yc: {yc}')
    print()

    return ax.plot(xc, yc, marker="o", markersize=2,
                   markeredgecolor=color, markerfacecolor=color)


def show_corner_bb(im, bb, color=None):

    # Create axes
    ax = plt.gca()

    # Change origin of axes
    ax.invert_yaxis()

    # Display the image
    ax.imshow(im)

    # Add the patch to the axes
    ax.add_patch(create_corner_rect(ax, bb, color))

    # Add the patch to the axes
    ax.add_patch(create_center_point(ax, bb, color)[0])

    return ax


def put_text(ax, img_size, bbox, class_name, color=None):

    # Getting img width and height
    img_c, img_w, img_h = img_size

    if torch.is_tensor(bbox):
        bbox = bbox.tolist()

    # Getting bbox coordinates (x1, y1, x2, y2)
    left = bbox[0]
    right = bbox[2]

    top = bbox[1]
    bot = bbox[3]

    # Formatting class name
    label = '{:s}:'.format(class_name)
    # label += ' {0:.2f}%'.format(confidence)

    # Get img center value
    img_center = img_w // 2

    # Check if bbox is on left side or right side
    if (left - img_center) > (right - img_center):
        # Left side
        label_pos_x = right

    else:
        label_pos_x = left

    # Getting width of bbox
    # bbox_w = right - left

    # Adding width bbox offset to label (extra movement on x-axis)
    # label_pos_x = label_pos_x + bbox_w
    label_pos_x = label_pos_x + 0.5

    # Getting y-axis position
    label_pos_y = top - 2.5

    return ax.text(label_pos_x, label_pos_y, label,
                   bbox=dict(facecolor=color, edgecolor=color, alpha=1),
                   fontsize=12, weight='bold')


def display_bbox(ax, dataset_name, img_size, orig_bbox, class_id=None,
                 in_format='xyxy', color='y', line_width=1):

    if type(orig_bbox) == np.ndarray:
        bboxes = torch.from_numpy(orig_bbox)

    elif type(orig_bbox) == list:
        bboxes = torch.as_tensor(orig_bbox)

    elif type(orig_bbox) == tuple:
        bboxes = torch.as_tensor(orig_bbox)

    elif torch.is_tensor(orig_bbox):
        bboxes = orig_bbox.clone()

    # if class_name:
    #     assert len(bboxes) == len(class_name)

    # Convert boxes to xywh format
    bboxes = ops.box_convert(bboxes, in_fmt=in_format, out_fmt='xywh')
    # box = bboxes.unsqueeze(0)

    if len(list(bboxes.size())) > 1:

        for bbox in bboxes:

            x, y, w, h = bbox.numpy()

            # Getting rectangle of bbox
            rect = patches.Rectangle((x, y), w, h, linewidth=line_width,
                                    edgecolor=color, facecolor='none')
            # Add to
            ax.add_patch(rect)

    else:
        x, y, w, h = bboxes.numpy()

        # Getting rectangle of bbox
        rect = patches.Rectangle((x, y), w, h, linewidth=line_width,
                                 edgecolor=color, facecolor='none')
        # Add to
        ax.add_patch(rect)

        if class_id is not None:

            # Getting class name
            class_name = map_class(dataset_name, "id", class_id)

            # Set label
            put_text(ax, img_size, orig_bbox, class_name, color)

    return ax


def show_sample(img, show_cfg):

    # Get show configuration
    task_type = show_cfg["task_type"]
    label = show_cfg["class_id"]

    # Create axes
    ax = plt.gca()

    # Change origin of axes
    ax.invert_yaxis()

    # Display the image
    ax.imshow(img)

    # Check task type
    if task_type.lower() == 'c':
        # Classification task
        ax.set_xlabel(label)

    elif task_type.lower() == 'd':
        # Detection task
        dataset_name = show_cfg["dataset_name"]
        in_format = show_cfg["in_format"]
        color = show_cfg["color"]
        line_width = show_cfg["line_width"]
        bbox = show_cfg["bbox"]

        # show bbox
        display_bbox(ax, dataset_name, img.shape, bbox, label,
                     in_format, color, line_width)

    else:
        raise ValueError(f"{task_type.lower()} doesn't exists")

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


def show_bbox(dataset_name, img, img_size, bboxes, classes=None,
              in_format='xyxy', color='y', line_width=1):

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

    # Add the patch to the axes
    display_bbox(ax, dataset_name, img_size, bboxes, classes,
                 in_format, color, line_width)

    return ax


def show_grid(img, x_points, y_points, special_point=None):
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

    # Get img area
    img_w, img_h, img_c = img.shape
    area_point = img_w // 2
    # area_point = img_w * img_h

    # Add the patch to the axes
    # ax.add_patch(display_grid(ax, x_points, y_points, special_point))
    display_grid(ax, x_points, y_points, special_point, area_point)

    return ax


def display_grid(ax, x_points, y_points, special_point=None, area_point=128):
    # plot grid
    for x in x_points:
        for y in y_points:
            ax.scatter(x, y, color="w", marker='+', s=area_point)

    # plot a special point we want to emphasize on the grid
    if special_point:
        x, y = special_point
        ax.scatter(x, y, color="red", marker='+', s=area_point*2)

    return ax
