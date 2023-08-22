'''
Script to analyze the normal distribution
'''

import pathmagic

import os
import gc
import sys
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from modules.utils import _init_logger, get_path

# Ignore noqa pep8
assert pathmagic


def plot_hist(dataset, data_type, fig_name):
    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 18
    legend_size = 16

    if data_type.lower() == 'acc':
        xlabel = 'ACC'
    elif data_type.lower() == 'fps':
        xlabel = 'FPS'
    else:
        raise ValueError("[ERROR] Not valid data type")

    plt.figure(figsize=(fig_size_w, fig_size_h))

    plt.hist(dataset, bins=10)
    plt.xlabel(xlabel, fontsize=font_size)
    plt.ylabel('Clases', fontsize=font_size)
    # plt.title('Distribution of Accuracies')

    plt.grid(True)
    plt.tick_params(axis='both', which='both', labelsize=label_size, pad=8)

    plt.savefig(fig_name, format='svg', dpi=300)
    plt.close()


def box_plot(data, fig_name):
    font_size = 24
    fig_size_w = 12
    fig_size_h = 10
    label_size = 18
    legend_size = 16

    plt.figure(figsize=(fig_size_w, fig_size_h))

    # Plot the box plot or violin plot
    plt.boxplot(data)

    # Add labels and title to the plot
    plt.xlabel('Groups', fontsize=font_size)
    plt.ylabel('Values', fontsize=font_size)

    # plt.title('Kruskal-Wallis Test')
    plt.grid(True)

    plt.tick_params(axis='both', which='both', labelsize=label_size, pad=8)

    plt.savefig(fig_name, format='svg', dpi=300)
    plt.close()


def read_txt(filename):

    # Open the file in read mode
    with open(filename, 'r') as file:
        # Read all lines and store them in a list
        lines = file.readlines()

    # Remove the newline character from each line and convert them to floats
    accuracies = [float(line.strip()) for line in lines]

    return accuracies


def get_img_size(model_version):

    if model_version.lower() == "s":
        return "112"
    elif model_version.lower() == "m":
        return "224"
    else:
        raise ValueError(f'[ERROR] Not valid model version: {model_version.lower()}')


def read_fps_results(model_version):

    img_size = get_img_size(model_version)

    res_path = get_path('results')

    # Read txt results
    results_file = res_path + "egenetx" + img_size + "-perf-fps.txt"
    fps = read_txt(results_file)

    dataset_fps = np.array(fps).flatten()
    fig_name = res_path + "hist-" + img_size + "-fps-distribution.svg"
    plot_hist(dataset_fps, "fps", fig_name)

    mean = np.mean(dataset_fps)
    median = np.median(dataset_fps)
    print(f"[INFO] FPS Mean (version {img_size}): {mean}")
    print(f"[INFO] FPS Median (version {img_size}): {median}")

    skewness = stats.skew(dataset_fps)
    kurtosis = stats.kurtosis(dataset_fps)
    print(f"[INFO] FPS Skewness (version {img_size}): {skewness}")
    print(f"[INFO] FPS Kurtosis (version {img_size}): {kurtosis}")

    _, p_value = stats.shapiro(dataset_fps)

    if p_value > 0.05:
        print("The GTSRB data follows a normal distribution.")
    else:
        print("The GTSRB data does not follow a normal distribution.")

    return fps


def read_acc_results(model_version):

    img_size = get_img_size(model_version)

    res_path = get_path('results')

    # Read txt results
    results_file = res_path + "gtsrbx" + img_size + "-test-class-accs.txt"
    accs_gtsrb = read_txt(results_file)

    # Read txt results
    results_file = res_path + "lisacx" + img_size + "-test-class-accs.txt"
    accs_lisac = read_txt(results_file)

    dataset_gtsrb = np.array(accs_gtsrb).flatten()
    fig_name = res_path + "hist-" + img_size + "-gtsrb-distribution.svg"
    plot_hist(dataset_gtsrb, "acc", fig_name)

    mean = np.mean(dataset_gtsrb)
    median = np.median(dataset_gtsrb)
    print(f"[INFO] GTSRB Mean: {mean}")
    print(f"[INFO] GTSRB Median: {median}")

    skewness = stats.skew(dataset_gtsrb)
    kurtosis = stats.kurtosis(dataset_gtsrb)
    print(f"[INFO] GTSRB Skewness: {skewness}")
    print(f"[INFO] GTSRB Kurtosis: {kurtosis}")

    _, p_value = stats.shapiro(dataset_gtsrb)

    if p_value > 0.05:
        print("The GTSRB data follows a normal distribution.")
    else:
        print("The GTSRB data does not follow a normal distribution.")

    dataset_lisac = np.array(accs_lisac).flatten()
    fig_name = res_path + "hist-" + img_size + "-lisac-distribution.svg"
    plot_hist(dataset_lisac, "acc", fig_name)

    mean = np.mean(dataset_lisac)
    median = np.median(dataset_lisac)
    print(f"[INFO] LISAC Mean: {mean}")
    print(f"[INFO] LISAC Median: {median}")

    skewness = stats.skew(dataset_lisac)
    kurtosis = stats.kurtosis(dataset_lisac)
    print(f"[INFO] LISAC Skewness: {skewness}")
    print(f"[INFO] LISAC Kurtosis: {kurtosis}")

    _, p_value = stats.shapiro(dataset_lisac)

    if p_value > 0.05:
        print("The LISAC data follows a normal distribution.")
    else:
        print("The LISAC data does not follow a normal distribution.")

    return accs_gtsrb, accs_lisac


def h_kw_test(dataset_name, group1_data, group2_data):
    print(f'[INFO] Dataset: {dataset_name}')

    # Combine the data from all groups into a single list or array
    data = [group1_data, group2_data]

    # Perform the Kruskal-Wallis test
    H, p_value = stats.kruskal(*data)

    # Round to 2 decimals
    # H = round(H, 6)
    # p_value = round(p_value, 6)

    # Create a list of results
    results = []

    # Print the test statistic (H) and p-value
    print("[INFO] Test statistic (H):", H)
    print("[INFO] p-value:", p_value)

    # Check the significance level to determine if the null hypothesis is rejected
    alpha = 0.05  # Significance level
    if p_value < alpha:
        print("[INFO] (Alpha=0.05) There is a significant difference between the medians of the groups.")
        accepted = False
    else:
        print("[INFO] (Alpha=0.05) There is no significant difference between the medians of the groups.")
        accepted = True

    # Create dictionary with results
    kw_res = {"H": f"{H:.4e}", "p-value": f"{p_value:.4e}",
              "alpha": alpha, "H0": accepted}

    # Add results
    results.append(kw_res)

    # Check the significance level to determine if the null hypothesis is rejected
    alpha = 0.01  # Significance level
    if p_value < alpha:
        print("[INFO] (Alpha=0.01) There is a significant difference between the medians of the groups.")
        accepted = False
    else:
        print("[INFO] (Alpha=0.01) There is no significant difference between the medians of the groups.")
        accepted = True

    # Create dictionary with results
    kw_res = {"H": f"{H:.4e}", "p-value": f"{p_value:.4e}",
              "alpha": alpha, "H0": accepted}

    # Add results
    results.append(kw_res)

    # Create the DataFrame 
    df_hkw = pd.DataFrame(results)

    # Add new results of Kruskal-Wallis Test
    res_path = get_path('results')
    csv_htest = res_path + dataset_name + "-htest.csv"
    df_hkw.to_csv(csv_htest)

    # Results path
    fig_name = res_path + dataset_name + "-box-kw-test.svg"

    # Plot and save box plots
    box_plot(data, fig_name)


def main():

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('eval')
    _logger = logging.getLogger('eval')
    _logger.info('Evaluation started')

    # Cleaning memory
    gc.collect()

    # Read results from small and medium versions
    res_small_gtsrb, res_small_lisac = read_acc_results("s")
    res_medium_gtsrb, res_medium_lisac = read_acc_results("m")
    _logger.info('Accuracy results red')

    h_kw_test("gtsrb", res_small_gtsrb, res_medium_gtsrb)
    h_kw_test("lisac", res_small_lisac, res_medium_lisac)
    _logger.info('Kruskal-Wallis test for ACC')

    # Read results from small and medium versions
    res_small_fps = read_fps_results("s")
    res_medium_fps = read_fps_results("m")
    _logger.info('FPS results red')

    h_kw_test("fps", res_small_fps, res_medium_fps)
    _logger.info('Kruskal-Wallis test for FPS')


if __name__ == "__main__":
    main()
