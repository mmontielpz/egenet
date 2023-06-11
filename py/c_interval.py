'''
Script to analyze the confidence interval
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


def plot_ci(fig_path, ci_type, data):

    raw_data = data["raw"]
    mean = data["mean"]
    ci = data["ci"]

    # Round to four prec
    # raw_data = [round(x, 4) for x in raw_data]
    mean = round(mean, 4)
    ci_sup = round(ci[1], 4)
    ci_inf = round(ci[0], 4)

    if ci_type.lower() == "acc":
        ylabel = "ACC"
    elif ci_type.lower() == "fps":
        ylabel = "FPS"
    else:
        raise ValueError("[ERROR] Not supported CI Type")

    font_size = 16
    fig_size_w = 12
    fig_size_h = 10
    label_size = 14
    legend_size = 16

    # Plot the class distribution
    # plt.figure(figsize=(fig_size_w, fig_size_h))
    fig, ax = plt.subplots(figsize=(fig_size_w, fig_size_h))

    ax.bar(range(len(raw_data)), raw_data, align='center', alpha=0.5)
    ax.axhline(y=mean, color='r', linestyle='--', label='Media muestral')
    ax.axhline(y=ci_sup, color='g', linestyle='--', label='Intervalo de Confianza')
    ax.axhline(y=ci_inf, color='g', linestyle='--')

    # Define the linspace ticks on the y-axis
    linspace_ticks = np.linspace(0, 1.05, 6)

    # Define the extra ticks
    extra_ticks = [ci_inf, mean, ci_sup]
    # extra_ticks = [mean]

    # Concatenate the extra ticks with the linspace ticks
    yticks = np.concatenate((extra_ticks, linspace_ticks))
    yticks = np.round(yticks, decimals=4)

    # Set the extra ticks on the y-axis
    ax.set_yticks(yticks, rotation=45)

    # Adjust the limits of the y-axis to include the extra ticks
    ax.set_ylim(0, 1.05)

    # Set the tick labels on the y-axis
    ytick_labels = ax.set_yticklabels(yticks)

    # Specify the indices of the ticks to be highlighted
    idx_mean = np.where(yticks == mean)[0]
    highlight_indices = [idx_mean]
    # highlight_indices = [1, 4, 7]

    # Iterate over the tick labels and modify the appearance for the highlighted ticks
    for i, label in enumerate(ytick_labels):
        if i in highlight_indices:
            label.set_fontweight('bold')  # Make the tick label bold
            label.set_color('red')  # Change the tick label color to red

    # Specify the indices of the ticks to be highlighted
    idx_mean = np.where(yticks == mean)[0]
    highlight_indices = [idx_mean]
    # highlight_indices = [1, 4, 7]

    # Iterate over the tick labels and modify the appearance for the highlighted ticks
    for i, label in enumerate(ytick_labels):
        if i in highlight_indices:
            label.set_fontweight('bold')  # Make the tick label bold
            label.set_color('red')  # Change the tick label color to red

    ax.set_xlabel('Muestra', fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    # plt.title('Tiempos de respuesta y intervalo de confianza')

    plt.tick_params(axis='both', which='major',
                    labelsize=label_size, size=6, pad=20)

    plt.grid(True)
    plt.legend(fontsize=legend_size)
    plt.tight_layout()

    # Create fig name
    fig_name = ylabel + ".svg"
    plt.savefig(fig_path + fig_name, format='svg', dpi=300)


def read_txt(filename):

    # Open the file in read mode
    with open(filename, 'r') as file:
        # Read all lines and store them in a list
        lines = file.readlines()

    # Remove the newline character from each line and convert them to floats
    data = [float(line.strip()) for line in lines]

    return data


def confidence_interval(filename, data):

    # Calculamos la media y la desviación estándar de la muestra
    media_muestra = np.mean(data)
    desviacion_muestra = np.std(data)
    print("Media muestra:", media_muestra)
    print("Desviación  muestra:", desviacion_muestra)

    # Definimos el nivel de confianza deseado (por ejemplo, 95%)
    nivel_confianza = 0.95

    # Calculamos el valor crítico de t para el nivel de confianza y el tamaño
    # de la muestra
    valor_critico_t = stats.t.ppf((1 + nivel_confianza) / 2, len(data) - 1)
    print("Valor crítico t:", valor_critico_t)

    # Calculamos el intervalo de confianza
    intervalo_confianza = (media_muestra - (valor_critico_t * (desviacion_muestra / np.sqrt(len(data)))),
                       media_muestra + (valor_critico_t * (desviacion_muestra / np.sqrt(len(data)))))

    # Imprimimos el intervalo de confianza
    print("Intervalo de confianza:", intervalo_confianza)

    res_mean = round(media_muestra, 4)
    res_std = round(desviacion_muestra, 4)
    valor_critico_t = round(valor_critico_t, 4)

    ci_sup = round(intervalo_confianza[1], 4)
    ci_inf = round(intervalo_confianza[0], 4)

    ci_res = {"ci_sup": ci_sup, "ci_inf": ci_inf,
              "mean": res_mean, "std": res_std,
              "critico_t": valor_critico_t, "confianza": nivel_confianza}

    # Create data frame
    df_ci = pd.DataFrame([ci_res])
    df_ci.to_csv(filename)

    return {"raw": data, "mean": media_muestra, "ci": intervalo_confianza}


def main():

    # Cleaning screen
    os.system("clear")

    # Create logger
    _init_logger('eval')
    _logger = logging.getLogger('eval')
    _logger.info('Evaluation started')

    # Cleaning memory
    gc.collect()

    # Read ACCs
    res_path = get_path('results')
    results_file = res_path + "gtsrbx224-test-class-accs.txt"
    accs = read_txt(results_file)
    _logger.info('Accuracy results red')

    # Read FPS
    res_path = get_path('results')
    results_file = res_path + "egenetx224-perf-fps.txt"
    fps = read_txt(results_file)

    min_fps = min(fps)
    max_fps = max(fps)

    fps = [(x - min_fps) / (max_fps - min_fps) for x in fps]
    _logger.info('FPS results red')

    # Confidence Interval for ACC
    res_path = get_path('results')
    ci_acc = res_path + "ci-acc.csv"
    res_ci = confidence_interval(ci_acc, accs)
    plot_ci(res_path, "acc", res_ci)
    _logger.info('Confidence Interval for ACC')

    ci_fps = res_path + "ci-fps.csv"
    res_ci = confidence_interval(ci_fps, fps)
    plot_ci(res_path, "fps", res_ci)
    _logger.info('Confidence Interval for FPS')


if __name__ == "__main__":
    main()
