import pathmagic

import os
import pathlib
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split

from config import map_gtsrb_class_by_id, map_gtsrb_class_by_name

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


def map_classes(dataset_name, map_type, id):

    if dataset_name.lower() == 'gtsrb':

        # Map by class id
        if map_type.lower() == 'id':
            class_name = map_gtsrb_class_by_id[id]

        # Map by class name
        elif map_type.lower() == 'name':
            class_name = map_gtsrb_class_by_name[id]

        else:
            raise ValueError(f"{map_type} doesn't exists")

    elif dataset_name.lower() == 'lisa':
        pass
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return class_name


def get_num_classes(dataset_name):

    if dataset_name.lower() == 'gtsrb':

        num_classes = 43

    elif dataset_name.lower() == 'lisa':
        pass
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def count_samples(dataset_name, data_frame):

    if dataset_name.lower() == 'gtsrb':
        column_label = 'label'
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


def get_major_minor_classes(class_samples, num_samples):

    # Order dictionary ascending way
    class_samples = {k: v for k, v in sorted(class_samples.items(), key=lambda item: item[1])}

    minor_classes = {k: class_samples[k] for k in list(class_samples)[:num_samples]}

    major_classes = {k: class_samples[k] for k in list(class_samples)[-num_samples:]}

    return minor_classes, major_classes


def split_data(dataset_name, df, test_size):

    # Get class list based from specific dataset
    num_classes = get_num_classes(dataset_name)

    # Create list
    class_list = [class_id for class_id in range(0, num_classes)]

    # For each class
    train_list = []
    test_list = []

    for sign_class in class_list:

        # Extract specific class
        df_class = df.loc[df['label'] == sign_class]

        # Splitting data
        train_split, test_split = train_test_split(df_class,
                                                   test_size=test_size,
                                                   shuffle=True)
        # Adding to splits list
        train_list.append(train_split)
        test_list.append(test_split)

    # Merge train and test sets
    train_set = pd.concat(train_list)
    test_set = pd.concat(test_list)

    print("[+] Splitting data into train and test sets")

    return train_set, test_set
