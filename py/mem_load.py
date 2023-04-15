'''
Script to get the GPU-LOAD of the model for TSC in order to implement in
the embedded systems for real-time application.
'''

import pathmagic

import os
import gc
import re
import math
import time
import pathlib
import argparse
import numpy as np
import pandas as pd

import subprocess

# Ignore noqa pep8
assert pathmagic


def load_mem(used_mem, tot_mem):
    return (used_mem * 100) / tot_mem


def compute_avg(list_values):

    # Convert list to np array
    np_array = np.array(list_values)

    # Compute avg
    return float(np.mean(np_array))


def tegrastats_query(device, secs):

    if device.lower() == "workstation":
        cmd = "nvidia-smi -l 1 --query-gpu=utilization.gpu,memory.total,memory.used --format=csv"
    else:
        cmd = "tegrastats --interval 50"

    process = subprocess.Popen(cmd.split(), stdout=subprocess.PIPE)

    # Start time
    start_time = time.time()

    data = []
    while time.time() - start_time < secs:
        output = process.stdout.readline().decode()
        if output == '' and process.poll() is not None:
            break
        if output:

            if device.lower() == "workstation":

                # Get only the numbers from string
                memory_info = re.findall(r'\d+', output)

                if not memory_info:
                    continue

                # Getting the memory info
                gpu_util = memory_info[0]
                tot_memory = memory_info[1]
                used_memory = memory_info[2]

                # Convert to integers
                used_memory = int(used_memory)
                tot_memory = int(tot_memory)
                gpu_util = int(gpu_util)

                # Calculate the load memory %
                load_memory = load_mem(used_memory, tot_memory)

                # Collection memory data
                mem = [0, 0, used_memory, tot_memory, load_memory, gpu_util]

            else:

                if device.lower() == "xavier":
                    memory_info = output.split()[3]
                    swap_info = output.split()[7]
                elif device.lower() == "nano":
                    memory_info = output.split()[1]
                    swap_info = output.split()[5]
                else:
                    raise ValueError(f'The device name {device} is not available')

                # Getting the total RAM memory and used
                ram_memory = memory_info.split("/")[0]
                tot_memory = memory_info.split("/")[1]

                # Get only the numbers from string
                tot_memory = re.findall(r'\d+', tot_memory)[0]

                # Getting the swap memory used
                swap_memory = swap_info.split("/")[0]
                # print("[DEBUG] Memory used (MB):", memory_used)
                # print("[DEBUG] Swap used (MB):", swap_used)

                # Convert to integers
                ram_memory = int(ram_memory)
                tot_memory = int(tot_memory)
                swap_memory = int(swap_memory)

                # Calculate the total memory used (RAM + SWAP)
                used_memory = ram_memory + swap_memory

                # Calculate the load memory %
                load_memory = load_mem(used_memory, tot_memory)

                # Collection memory data
                mem = [ram_memory, swap_memory, used_memory,
                       tot_memory, load_memory]

            # Saving memory data
            data.append(mem)

            time.sleep(1)
            print("[INFO] Collecting memory data")

    return data


def main(args):

    # Cleaning screen
    os.system("clear")

    # Cleaning memory
    gc.collect()
    print('[INFO] Clear memory')

    # Run GPU-LOAD!!!
    print('[INFO] Running mem-load')
    res = tegrastats_query(args.device, args.secs)
    print('[INFO] Finished mem-load')
    print()

    ram = [x[0] for x in res]
    swap = [x[1] for x in res]
    mem = [x[2] for x in res]
    tot_mem = [x[3] for x in res]
    load_mem = [x[4] for x in res]
    gpu_util = [x[5] for x in res]
    print(gpu_util)

    ram = compute_avg(ram)
    swap = compute_avg(swap)
    mem = compute_avg(mem)
    tot_mem = compute_avg(tot_mem)
    load_mem = compute_avg(load_mem)
    gpu_util = compute_avg(gpu_util)
    print('[INFO] Compute Avg. Memory')
    print(f'[INFO] Used Memory Avg. (MB): {mem}')
    print()

    # Convert MB to GB
    ram = ram / 1024.0
    ram = math.ceil(ram * 100) / 100

    swap = swap / 1024.0
    swap = math.ceil(swap * 100) / 100

    mem = mem / 1024.0
    mem = math.ceil(mem * 100) / 100

    tot_mem = tot_mem / 1024.0
    tot_mem = math.ceil(tot_mem * 100) / 100

    # Round uper (2 precision)
    load_mem = math.ceil(load_mem * 100) / 100
    gpu_util = math.ceil(gpu_util * 100) / 100

    print(f'[RESULTS] RAM  (GB): {ram}')
    print(f'[RESULTS] SWAP (GB): {swap}')
    print(f'[RESULTS] USED MEM (GB): {mem}')
    print(f'[RESULTS] TOT MEM (GB): {tot_mem}')
    print(f'[RESULTS] LOAD MEM (%): {load_mem}')
    print(f'[RESULTS] GPU UTIL (%): {gpu_util}')

    # Create a dictionary with column names and lists
    col_names = ['device', 'model', 'ram',
                 'swap', 'used mem', 'tot mem', 'load mem']
    data = {'device': args.device, 'model': args.model, 'ram': ram,
            'swap': swap, 'used mem': mem, 'tot mem': tot_mem,
            'load mem': load_mem, 'gpu util': gpu_util}

    # Create data frame
    df_load = pd.DataFrame(data=data, columns=col_names, index=[0])

    # Save benchmark results
    res_path = pathlib.Path().absolute()
    res_path = res_path.parent
    res_path = str(res_path)

    res_path = res_path + "/results/"
    csv_metrics = res_path + args.device + "-" + args.model + \
        "x" + str(args.input) + "-memory.csv"
    df_load.to_csv(csv_metrics)
    print('[INFO] Saves results')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--device', type=str, default="xavier",
                        help='Set the device name')

    parser.add_argument('--model', type=str, default="egenet",
                        help='Set the model name')

    parser.add_argument('--input', type=int, default=28,
                        help='Set the model name')

    parser.add_argument('--secs', type=int, default=10,
                        help='Number of max secs to run the script')

    args = parser.parse_args()

    main(args)
