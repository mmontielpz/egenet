import pathmagic

import os
import shutil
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


def read_data():

    data_path = get_path('data')
    dataset_path = data_path + 'gtsrb/'
    origin_path = dataset_path + 'train_old/'
    output_path = dataset_path + 'train/'

    # Get path content
    anns = []
    num_sample = 0
    for file in os.listdir(origin_path):

        # Get path file
        path_file = os.path.join(origin_path, file)

        # Validate if it is a directory
        if os.path.isdir(path_file):

            # For files in subfolder
            for subfile in os.listdir(path_file):

                # Get csv file
                if subfile.endswith(".csv"):

                    # Read csv file
                    csv_file = path_file + '/' + subfile
                    data_frame = pd.read_csv(csv_file,
                                             sep=";",
                                             engine='python')

                    # Iterate data frame
                    for idx, row in data_frame.iterrows():

                        # Get sample name
                        orig_f = row[0]

                        # Get class id
                        label = row[-1]

                        # Create new sample name
                        new_f = output_path + str(num_sample).zfill(5) + '.ppm'
                        num_sample += 1

                        # Move file to new path
                        shutil.move(path_file + "/" + orig_f, new_f)

                        # Create annotation
                        ann = [new_f, label]
                        anns.append(ann)

                        # Logging
                        print(f"[INFO] Move file {new_f} for class {label}")

    # Create data frame from records
    col_names = ["filename", "label"]
    df = pd.DataFrame(anns, columns=col_names)

    # Create new annotations file
    csv_out = output_path + "gt_train.csv"
    df.to_csv(csv_out, sep=";", encoding='utf-8', index=False)


def create_gtsrb_test(num_sample):

    # Read GT Test
    data_path = get_path('data')
    dataset_path = data_path + 'gtsrb/'

    origin_path = dataset_path + "test_old/"
    output_path = dataset_path + 'test/'

    csv_test = origin_path + "gt_test.csv"
    data_frame = pd.read_csv(csv_test, sep=";", engine="python")

    # Iterate data frame
    anns = []
    for idx, row in data_frame.iterrows():

        # Get sample name
        orig_f = row[0]

        # Get class id
        label = row[-1]

        # Create new sample name
        new_f = output_path + str(num_sample).zfill(5) + '.ppm'
        num_sample += 1

        # Move file to new path
        shutil.move(origin_path + orig_f, new_f)

        # Create annotation
        ann = [new_f, label]
        anns.append(ann)

        # Logging
        print(f"[INFO] Move file {new_f} for class {label}")

    # Create data frame from records
    col_names = ["filename", "label"]
    df = pd.DataFrame(anns, columns=col_names)

    # Create new annotations file
    csv_out = output_path + "gt_test.csv"
    df.to_csv(csv_out, sep=";", encoding='utf-8', index=False)


def create_dataset():

    # Get data path
    data_path = get_path('data')
    dataset_path = data_path + 'gtsrb/'
    output_path = dataset_path + "dataset/"

    train_path = dataset_path + 'train/'
    test_path = dataset_path + 'test/'

    # Read train and test
    csv_train = train_path + 'gt_train.csv'
    df_train = pd.read_csv(csv_train, sep=";", engine="python")

    csv_test = test_path + "gt_test.csv"
    df_test = pd.read_csv(csv_test, sep=";", engine="python")

    # Merge train and test
    df_dataset = pd.concat([df_train, df_test], axis=0)

    # Iterate data frame
    anns = []
    for idx, row in df_dataset.iterrows():

        # Get sample name
        filename = row[0]

        # Get path name
        orig_path = os.path.dirname(filename)
        orig_path += '/'

        # Get base name
        filename = os.path.basename(filename)

        # Orig
        orig_filename = orig_path + filename

        # Out
        out_filename = output_path + filename

        # Get class id
        label = row[-1]

        # Move file to new path
        shutil.move(orig_filename, out_filename)

        # Create annotation
        ann = [filename, label]
        anns.append(ann)

        # Logging
        print(f"[INFO] Move file {filename} for class {label}")

    # Create data frame from records
    col_names = ["filename", "label"]
    df = pd.DataFrame(anns, columns=col_names)

    # Create new annotations file
    csv_out = output_path + "gt_dataset.csv"
    df.to_csv(csv_out, sep=";", encoding='utf-8', index=False)


def get_gtsrb_test(test_path):

    # Read csv
    csv_file = test_path + "gt_test_old.csv"
    data_frame = pd.read_csv(csv_file, sep=";", engine='python')

    # Get max and min class num ids
    min_class_id = data_frame["ClassId"].min()
    max_class_id = data_frame["ClassId"].max()

    for class_id in range(min_class_id, max_class_id+1):

        # Create class path
        class_path = test_path + str(class_id) + '/'
        make_directory(class_path)

        class_samples = data_frame.loc[data_frame['ClassId'] == class_id]

        # Get filename column
        filenames = class_samples["Filename"].tolist()

        # Add origin path
        orig_files = [test_path + f for f in filenames]

        # Move files
        for f in orig_files:

            # Get filename
            mov_f = os.path.basename(f)

            # Move files
            shutil.move(f, class_path + mov_f)

            # Logging
            print(f"[INFO] Move file {f} for class {class_id}")


def extract_data(data_cfg):

    # Get data configuration
    dataset_name = data_cfg["dataset_name"]
    data = data_cfg["data"]
    data_type = data_cfg["data_type"]
    column_id = data_cfg["column_id"]
    data_path = data_cfg["data_path"]

    # Get path output path
    output_path = get_path('data')
    output_path += dataset_name + '/'
    output_path += data_type + '/'

    # Get max and min class num ids
    min_class_id = data[column_id].min()
    max_class_id = data[column_id].max()

    for class_id in range(min_class_id, max_class_id+1):

        # Create class path
        class_path = output_path + str(class_id) + '/'
        make_directory(class_path)

        class_samples = data.loc[data[column_id] == class_id]

        # Get filename column
        filenames = class_samples["filename"].tolist()

        # Add origin path
        orig_files = [data_path + f for f in filenames]

        # Move files
        for f in orig_files:

            # Get filename
            copy_f = os.path.basename(f)

            # Copy files
            shutil.copy(f, class_path + copy_f)

            # Logging
            print(f"[INFO] Copy file {f} for class {class_id}")
