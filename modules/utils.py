from modules.packages import *


def compute_avg(list_values):

    # Convert list to np array
    np_array = np.array(list_values)

    # Compute avg
    return float(np.mean(np_array))


def get_major_minor_classes(class_samples, num_samples):

    # Order dictionary ascending way
    class_samples = {k: v for k, v in sorted(class_samples.items(), key=lambda item: item[1])}

    minor_classes = {k: class_samples[k] for k in list(class_samples)[:num_samples]}

    major_classes = {k: class_samples[k] for k in list(class_samples)[-num_samples:]}

    return minor_classes, major_classes


def set_model_cfg(new_cfg, model_cfg):

    # Set model configuration
    model_cfg.INIT_EXP_RATIO = new_cfg["init_exp_ratio"]
    model_cfg.EXP_RATIO = new_cfg["exp_ratio"]
    model_cfg.MAX_FEATURES = new_cfg["max_fts"]
    model_cfg.MIN_FEATURES_RATIO = new_cfg["min_fts_ratio"]

    return model_cfg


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


def make_directory(path):
    try:
        os.mkdir(path)
        return True
    except Exception:
        return False


def copy_data(source_data, destination_data):
    try:
        shutil.copy(source_data, destination_data)
        print(f"File {destination_data} copied successfully.")

    # If source and destination are same
    except shutil.SameFileError:
        print("Source and destination represents the same file.")

    # If there is any permission issue
    except PermissionError:
        print("Permission denied.")

    # For other errors
    except Exception as e:
        print(f"Error occurred while copying file: {e}.")


def crop_img(img, x1, x2, y1, y2):
    return img[y1:y2, x1:x2]


def get_path(path_name):
    workspace_path = pathlib.Path().absolute()
    workspace_path = workspace_path.parent
    workspace_path = str(workspace_path)
    workspace_path = workspace_path + "/" + path_name + "/"
    return workspace_path


def count_samples(dataset_name, data_frame):
    if (
        not dataset_name.lower() == "gtsrb"
        and not dataset_name.lower() == "lisac"
        and not dataset_name.lower() == "lisad"
    ):
        raise ValueError(f"{dataset_name} doesn't found")

    # Get samples by class id
    min_class_id = data_frame["label"].min()
    max_class_id = data_frame["label"].max()

    classes = {}

    # Count samples by class
    for class_id in range(min_class_id, max_class_id + 1):
        # Get samples by class
        class_samples = data_frame.loc[data_frame["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

        # Get the numb of samples
        classes[class_id] = len(class_samples)

    return classes


def get_samples_per_class(dataset_name, train=True):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name} doesn't found")

    workspace_path = get_path("data")

    # Read data
    # dataset_path = "/workspace/nca2022/data/" + dataset_name + "/"
    dataset_path = workspace_path + dataset_name + "/"

    if train:
        mode = "train"
    else:
        mode = "test"

    csv_dataset = dataset_path + "gt_" + mode + ".csv"
    data = pd.read_csv(csv_dataset, sep=";", engine="python")

    # Get samples by class id
    min_class_id = data["label"].min()
    max_class_id = data["label"].max()

    # Count samples by class
    classes = []
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data.loc[data["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

        # Get the numb of samples
        classes.append(len(class_samples))

    return classes


def get_num_classes(dataset_name):
    if dataset_name.lower() == "gtsrb":
        num_classes = 43

    elif dataset_name.lower() == "lisac" or dataset_name.lower() == "lisad":
        # num_classes = 35
        num_classes = 15
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def _init_logger(logger_name):
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)-15s:%(levelname)s:%(module)s.py:%(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def split_data(dataset_name, df, test_size):
    if (
        not dataset_name.lower() == "gtsrb"
        and not dataset_name.lower() == "lisac"
        and not dataset_name.lower() == "lisad"
    ):
        raise ValueError(f"{dataset_name.lower()} doesn't found")

    # Get class list based from specific dataset
    num_classes = get_num_classes(dataset_name)

    # Create list
    class_list = [class_id for class_id in range(0, num_classes)]

    # For each class
    train_list = []
    test_list = []

    for sign_class in class_list:
        # Extract specific class
        df_class = df.loc[df["label"] == sign_class]

        # Getting the number of samples
        class_samples = len(df_class.index)

        if class_samples > 1:
            # Splitting data
            train_split, test_split = train_test_split(
                df_class, test_size=test_size, shuffle=True
            )
            # Adding to splits list
            train_list.append(train_split)
            test_list.append(test_split)

        else:
            train_list.append(df_class)

    # Merge train and test sets
    train_set = pd.concat(train_list)
    test_set = pd.concat(test_list)

    print("[+] Splitting data into train and test sets")

    return train_set, test_set
