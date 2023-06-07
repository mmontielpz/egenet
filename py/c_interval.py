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

    if ci_type.lower() == "acc":
        ylabel = "Accuracy"
    elif ci_type.lower() == "fps":
        ylabel = "FPS"
    else:
        raise ValueError("[ERROR] Not supported CI Type")

    plt.figure()

    plt.bar(range(len(raw_data)), raw_data, align='center', alpha=0.5)
    plt.axhline(y=mean, color='r', linestyle='--', label='Sample mean')
    plt.axhline(y=ci[0], color='g', linestyle='--', label='Confidence Interval')
    plt.axhline(y=ci[1], color='g', linestyle='--')

    plt.xlabel('Sample')
    plt.ylabel(ylabel)
    # plt.title('Tiempos de respuesta y intervalo de confianza')
    plt.grid(True)
    plt.legend()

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

    # Definimos el nivel de confianza deseado (por ejemplo, 95%)
    nivel_confianza = 0.95

    # Calculamos el valor crítico de t para el nivel de confianza y el tamaño
    # de la muestra
    valor_critico_t = stats.t.ppf((1 + nivel_confianza) / 2, len(data) - 1)

    # Calculamos el intervalo de confianza
    intervalo_confianza = (media_muestra - (valor_critico_t * (desviacion_muestra / np.sqrt(len(data)))),
                       media_muestra + (valor_critico_t * (desviacion_muestra / np.sqrt(len(data)))))

    # Imprimimos el intervalo de confianza
    print("Intervalo de confianza:", intervalo_confianza)

    # Open the file in write mode
    with open(filename, "w") as file:
        # Write the line to the file
        file.write(str(intervalo_confianza))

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
    ci_acc = res_path + "ci-acc.txt"
    res_ci = confidence_interval(ci_acc, accs)
    plot_ci(res_path, "acc", res_ci)
    _logger.info('Confidence Interval for ACC')

    ci_fps = res_path + "ci-fps.txt"
    res_ci = confidence_interval(ci_fps, fps)
    plot_ci(res_path, "fps", res_ci)
    _logger.info('Confidence Interval for FPS')


if __name__ == "__main__":
    main()
