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


def plot_hist(dataset, fig_name):
    plt.figure()

    plt.hist(dataset, bins=10)
    plt.xlabel('ACC')
    plt.ylabel('Clases')
    plt.grid(True)
    # plt.title('Distribution of Accuracies')

    if fig_name:
        plt.savefig(fig_name, format='svg', dpi=300)
    else:
        plt.show()

    plt.close()


def box_plot(data, fig_name):
    plt.figure()

    # Plot the box plot or violin plot
    plt.boxplot(data)

    # Add labels and title to the plot
    plt.xlabel('Grupos')
    plt.ylabel('Valores')
    # plt.title('Kruskal-Wallis Test')
    plt.grid(True)

    if fig_name:
        plt.savefig(fig_name, format='svg', dpi=300)
    else:
        plt.show()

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


def read_results(model_version):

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
    plot_hist(dataset_gtsrb, fig_name)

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
    plot_hist(dataset_lisac, fig_name)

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
    H = round(H, 2)
    p_value = round(p_value, 2)

    # Print the test statistic (H) and p-value
    print("[INFO] Test statistic (H):", H)
    print("[INFO] p-value:", p_value)

    # Check the significance level to determine if the null hypothesis is rejected
    alpha = 0.05  # Significance level
    if p_value < alpha:
        print("[INFO] (Alpha=0.05) There is a significant difference between the medians of the groups.")
        rejected = True
    else:
        print("[INFO] (Alpha=0.05) There is no significant difference between the medians of the groups.")
        rejected = False

    # Create dictionary with results
    kw_res = {"H": H, "p-value": p_value, "alpha": alpha, "H0": rejected}

    # Create data frame
    df_hkw = pd.DataFrame([kw_res])

    # Check the significance level to determine if the null hypothesis is rejected
    alpha = 0.01  # Significance level
    if p_value < alpha:
        print("[INFO] (Alpha=0.01) There is a significant difference between the medians of the groups.")
        rejected = True
    else:
        print("[INFO] (Alpha=0.01) There is no significant difference between the medians of the groups.")
        rejected = False

    # Create dictionary with results
    kw_res = {"H": H, "p-value": p_value, "alpha": alpha, "H0": rejected}
    df_hkw = df_hkw.append(kw_res, ignore_index=True)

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

    # Read results from medium version
    res_small_gtsrb, res_small_lisac = read_results("s")
    res_medium_gtsrb, res_medium_lisac = read_results("m")
    _logger.info('Results red')

    # plot_config()
    h_kw_test("gtsrb", res_small_gtsrb, res_medium_gtsrb)
    # plot_clear()

    h_kw_test("lisac", res_small_lisac, res_medium_lisac)
    _logger.info('Kruskal-Wallis test')


if __name__ == "__main__":
    main()
