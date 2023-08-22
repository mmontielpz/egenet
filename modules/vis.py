import pathmagic

from modules.packages import *

from config import map_gtsrb_class_by_name
from config import map_lisa_class_by_name

assert pathmagic


def plot_clear():
    plt.figure().clear()
    plt.close()
    plt.cla()
    plt.clf()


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

    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 20

    # Convert dict values to numpy array
    class_keys = list(class_samples.keys())
    class_samples = np.array(list(class_samples.values()))

    highest_index = np.argmax(class_samples)
    lowest_index = np.argmin(class_samples)

    colors = ["gray"] * len(class_samples)
    colors[highest_index] = "green"  # You can replace 'blue' with the desired color
    colors[lowest_index] = "blue"  # You can replace 'blue' with the desired color

    # Plot the class distribution
    plt.figure(figsize=(fig_size_w, fig_size_h))
    plt.bar(class_keys, class_samples, color=colors)
    plt.xlabel("Class Labels", fontsize=font_size)
    plt.ylabel("Number of Samples", fontsize=font_size)

    plt.tick_params(axis="both", which="major", labelsize=label_size, size=12, pad=16)
    plt.grid(True)

    # Plot red dashed line at y=100
    plt.axhline(y=100, color="red", linewidth=3, linestyle="--")

    plt.draw()
    plt.savefig(fig_name + ".svg", format="svg", dpi=300)
