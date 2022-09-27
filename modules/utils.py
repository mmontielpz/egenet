import pathmagic

import os
import shutil
import pathlib
import pickle
import pandas as pd

from config import map_gtsrb_class

assert pathmagic


def make_directory(path):
    try:
        os.mkdir(path)
        return True
    except Exception:
        return False


def pkl(file, objects, mode=False):
    data = None

    if mode:
        # Open pickle file write bytes
        pickle_file = open(file, "wb")

        # Dumping pickle file
        pickle.dump(objects, pickle_file)

    else:
        # Open pickle file read bytes
        pickle_file = open(file, "rb")

        # Load pickle data
        data = pickle.load(pickle_file)

    # Close pickle file
    pickle_file.close()

    return data


def get_path(path_name):
    workspace_path = pathlib.Path().absolute()
    workspace_path = workspace_path.parent
    workspace_path = str(workspace_path)
    workspace_path = workspace_path + '/' + path_name + '/'
    return workspace_path


def map_classes(dataset_name, class_id):

    if dataset_name.lower() == 'gtsrb':

        class_name = map_gtsrb_class[class_id]

    elif dataset_name.lower() == 'lisa':
        pass
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return class_name


def count_samples(dataset_name, data_frame):

    if dataset_name.lower() == 'gtsrb':
        column_label = 'ClassId'
    elif dataset_name.lower() == 'lisa':
        column_label = 'meh'
    else:
        raise ValueError(f"{dataset_name} doesn't found")

    # Get samples by class id
    min_class_id = data_frame[column_label].min()
    max_class_id = data_frame[column_label].max()

    classes = {}
    # Count samples by class
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data_frame.loc[data_frame[column_label] == class_id]

        # Append class samples
        class_samples = class_samples[column_label].tolist()

        # Get the numb of samples
        classes[class_id] = len(class_samples)

    return classes


def get_gtsrb_data():

    # Get data path
    data_path = get_path('data')
    data_path += 'gtsrb/'
    test_path = data_path + 'test/'

    # Read csv
    csv_file = data_path + "gt_test.csv"
    data_frame = pd.read_csv(csv_file, sep=";", engine='python')

    # print(data_frame.columns)

    # Get max and min class num ids
    min_class_id = data_frame["ClassId"].min()
    max_class_id = data_frame["ClassId"].max()

    for class_id in range(min_class_id, max_class_id+1):

        # Create class path
        class_path = test_path + str(class_id) + '/'
        # class_path = test_path + str(class_id)
        make_directory(class_path)

        class_samples = data_frame.loc[data_frame['ClassId'] == class_id]

        # Get filename column
        filenames = class_samples["Filename"].tolist()

        # Add origin path
        orig_files = [test_path + f for f in filenames]
        # mov_files = [class_path + f for f in filenames]

        # Move files
        for f in orig_files:

            # Get filename
            mov_f = os.path.basename(f)

            # Mov files
            shutil.move(f, class_path + mov_f)

            # Logging
            print(f"[INFO] Move file {f} for class {class_id}")

# Test functions
# get_gtsrb_data()
