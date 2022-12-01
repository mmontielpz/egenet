import pathmagic

import os
import torch
import shutil
import pathlib
import pickle
import random
import numpy as np
import pandas as pd

from torchvision import ops

from typing import Optional
from sklearn.model_selection import train_test_split

assert pathmagic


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
    except:
        print("Error occurred while copying file.")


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


def get_num_classes(dataset_name):

    if dataset_name.lower() == 'gtsrb':
        num_classes = 43

    elif dataset_name.lower() == 'lisac' or dataset_name.lower() == 'lisad':
        num_classes = 35
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return num_classes


def count_samples(dataset_name, data_frame):

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
        raise ValueError(f"{dataset_name} doesn't found")

    # Get samples by class id
    min_class_id = data_frame["label"].min()
    max_class_id = data_frame["label"].max()

    classes = {}
    # Count samples by class
    for class_id in range(min_class_id, max_class_id+1):

        # Get samples by class
        class_samples = data_frame.loc[data_frame["label"] == class_id]

        # Append class samples
        class_samples = class_samples["label"].tolist()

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

    if not dataset_name.lower() == 'gtsrb' and not dataset_name.lower() == 'lisac' \
            and not dataset_name.lower() == 'lisad':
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
        df_class = df.loc[df['label'] == sign_class]

        # Getting the number of samples
        class_samples = len(df_class.index)

        if class_samples > 1:

            # Splitting data
            train_split, test_split = train_test_split(df_class,
                                                       test_size=test_size,
                                                       shuffle=True)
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


def inv_norm(tensor):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor


def check_img(img):

    if torch.is_tensor(img):
        img = inv_norm(img)
        img = torch.permute(img, (1, 2, 0))
        img = np.array(img)

    else:
        raise ValueError("The image type is not a Torch Tensor!")

    return img


def torch_one_hot(target: torch.Tensor,
                  num_classes: Optional[int] = None) -> torch.Tensor:
    """
    Compute one hot encoding of input tensor
    Args:
        target: tensor to be converted
        num_classes: number of classes. If :attr:`num_classes` is None,
            the maximum of target is used
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if num_classes is None:
        num_classes = int(target.max().detach().item() + 1)
    dtype, device = target.dtype, target.device
    target_onehot = torch.zeros(*target.shape, num_classes, dtype=dtype, device=device)
    return target_onehot.scatter_(1, target.unsqueeze_(1), 1.0)


def one_hot_batch(target: torch.Tensor,
                  num_classes: Optional[int] = None,
                  dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    Compute one hot for input tensor (assumed to a be batch and thus saved
    into first dimension -> input should only have one channel)
    Args:
        target: long tensor to be converted
        num_classes: number of classes.
            If :attr:`num_classes` is None, the maximum of target is used
        dtype: optionally changes the dtype of the onehot encoding
    Returns:
        torch.Tensor: one hot encoded tensor
    """
    if target.dtype != torch.long:
        raise TypeError(f"Target tensor needs to be of type torch.long, found {target.dtype}")

    if target.ndim in [0, 1]:
        return torch_one_hot(target, num_classes)
    else:
        if num_classes is None:
            num_classes = int(target.max().detach().item() + 1)
        _dtype, device, shape = target.dtype, target.device, target.shape
        if dtype is None:
            dtype = _dtype
        target_onehot = torch.zeros(shape[0], num_classes, *shape[2:], dtype=dtype, device=device)
        return target_onehot.scatter_(1, target, 1.0)


def bb_area(left_top_corner, right_bottom_corner):
    hw = torch.clamp(right_bottom_corner - left_top_corner, min=0.0)
    return hw[..., 0] * hw[..., 1]


def gen_dummy_bbox(img_size, min_area):

    # Getting width and height of image
    img_c, img_h, img_w = img_size

    x1 = img_w
    x2 = img_w
    y1 = 0
    y2 = 0
    bbox_w = img_w
    bbox_h = 0
    bbox_area = 0
    flag = False

    while (bbox_w > bbox_h) or (bbox_area < min_area) or flag:

        # Generate a number > 0 and <= img width
        x2 = [n for n in np.random.randint(1, img_w, 100) if n > 1 and n < img_w]
        y2 = [n for n in np.random.randint(1, img_h, 100) if n > 1 and n < img_h]

        if not x2 or not y2:
            flag = True
            continue
        else:
            flag = False

        # Select random choice
        x2 = random.choice(x2)
        y2 = random.choice(y2)

        # Generate a number > 0 and <= img width
        x1 = [n for n in np.random.randint(1, x2, 100) if n > 1 and n < x2]
        y1 = [n for n in np.random.randint(1, y2, 100) if n > 1 and n < y2]

        if not x1 or not y1:
            flag = True
            continue
        else:
            flag = False

        # Select random choice
        x1 = random.choice(x1)
        y1 = random.choice(y1)

        # Calculate area of bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        bbox_area = round(bbox_w * bbox_h)

        # print(f'box area: {bbox_area}')

    return [x1, y1, x2, y2]


def gen_dummy_od_sample(img_size, min_area):

    # Create dummy img
    dummy_img = torch.zeros(size=img_size).to(torch.uint8)

    # Create dummy gt bbox
    dummy_bb = gen_dummy_bbox(img_size, min_area)

    return dummy_img, dummy_bb


def xy2cxcy(bbs):
    """
    Convert bounding boxes from boundary coordinates (x1, y1, x2, y2)
    to center-size coordinates (cx, cy, w, h).

    :param bbs: bounding boxes in boundary coordinates, a tensor of size
    (n_bboxes, 4)
    :return: bounding boxes in center-size coordinates, a tensor of size
    (n_bboxes, 4)
    """

    x1, y1, x2, y2 = bbs[:, 0], bbs[:, 1], bbs[:, 2], bbs[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    boxes = torch.stack((cx, cy, w, h), axis=-1)
    return boxes


def cxcy2xy(bbs):
    """
    Convert bounding boxes from center-size coordinates (cx, cy, w, h)
    to boundary coordinates (x1, y1, x2, y2).

    :param cxcy: bounding boxes in center-size coordinates, a tensor of size
    (n_boxes, 4)
    :return: bounding boxes in boundary coordinates, a tensor of size
    (n_boxes, 4)
    """
    cx, cy, w, h = bbs[:, 0], bbs[:, 1], bbs[:, 2], bbs[:, 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = torch.stack((x1, y1, x2, y2), axis=-1)
    return boxes


class AnchorGenerator:

    def __init__(self,
                 img_size,
                 out_size,
                 mode,
                 anchor_scales,
                 anchor_ratios):

        self.mode = mode
        self.out_size = out_size
        self.out_w = list(out_size)[0]
        self.out_h = list(out_size)[1]
        self.img_w = img_size.shape[1]
        self.img_h = img_size.shape[2]
        self.anchor_scales = anchor_scales
        self.anchor_ratios = anchor_ratios

        self.anchor_boxes = self.init_anchor_boxes()

    def get_anchor_centers(self):

        # Calculate anchor points for both axis x and y
        self.anchor_pts_x = torch.arange(0, self.out_w) + 0.5
        self.anchor_pts_y = torch.arange(0, self.out_h) + 0.5

    def get_scale_factors(self):

        # print("img width")
        # print(type(self.img_w))

        # Calculate scale factors for both width and height
        self.w_scale_factor = self.img_w // self.out_w
        self.h_scale_factor = self.img_h // self.out_h

    def get_anchor_base(self):

        # Get num of anchor boxes
        num_anchor_boxes = len(self.anchor_scales) * len(self.anchor_ratios)

        # Create empty anchor base
        anchor_base = torch.zeros(1, self.anchor_pts_x.size(dim=0),
                                  self.anchor_pts_y.size(dim=0),
                                  num_anchor_boxes, 4)

        # For each anchor point x and anchor point y we generate an anchor
        # boxes with some scale and ratio
        for ix, xc in enumerate(self.anchor_pts_x):
            for jx, yc in enumerate(self.anchor_pts_y):

                # Create empty anchor boxes
                anchor_boxes = torch.zeros((num_anchor_boxes, 4))
                anchor_idx = 0

                # For each scale and ratio generate an anchor box
                for i, scale in enumerate(self.anchor_scales):
                    for j, ratio in enumerate(self.anchor_ratios):

                        # Calculating its width and height
                        w = scale * ratio
                        h = scale

                        x_min = xc - w / 2
                        y_min = yc - h / 2
                        x_max = xc + w / 2
                        y_max = yc + h / 2

                        # Add new anchor box
                        anchor_boxes[anchor_idx, :] = torch.Tensor(
                            [x_min, y_min, x_max, y_max])

                        # Create new idx
                        anchor_idx += 1

                # Set anchor boxes to anchor base
                anchor_base[:, ix, jx, :] = ops.clip_boxes_to_image(
                    anchor_boxes, size=self.out_size)

        # Generate all anchor boxes
        return anchor_base.repeat(self.img_w, 1, 1, 1, 1)

    def get_bboxes_projection(self):
        assert self.mode in ['a2p', 'p2a']

        batch_size = self.anchor_boxes.size(dim=0)
        proj_bboxes = self.anchor_boxes.clone().reshape(batch_size, -1, 4)

        # Indicating padded bboxes
        invalid_bbox_mask = (proj_bboxes == -1)

        if self.mode.lower() == 'a2p':
            # Activation map to pixel img
            proj_bboxes[:, :, [0, 2]] *= self.w_scale_factor
            proj_bboxes[:, :, [1, 3]] *= self.h_scale_factor

        elif self.mode.lower() == 'p2a':
            # Pixel image to activation map
            proj_bboxes[:, :, [0, 2]] /= self.w_scale_factor
            proj_bboxes[:, :, [1, 3]] /= self.h_scale_factor

        else:
            raise ValueError(f"{self.mode.lower()} mode doesn't exists")

        # Fill padded bboxes back with -1
        proj_bboxes.masked_fill_(invalid_bbox_mask, -1)
        self.proj_bboxes = proj_bboxes.resize_as_(self.anchor_boxes)

    def get_random_anchor_pts(self):

        # Getting bboxes projection
        self.get_bboxes_projection()

        # Get random anchor points
        max_boxes = len(self.proj_bboxes[0])

        # Generate point coordinates for both x and y axis
        anchor_point_x = random.randint(0, max_boxes-1)
        anchor_point_y = random.randint(0, max_boxes-1)

        # Generation anchor centers projection
        anchor_pts_x_proj, anchor_pts_y_proj = self.gen_anchor_projections()

        # Create anchor centers points to project anchor
        anchor_pts_proj = (anchor_pts_x_proj[anchor_point_x],
                           anchor_pts_y_proj[anchor_point_y])
        # Select an anchor box
        return self.proj_bboxes[0][anchor_point_x, anchor_point_y], \
            anchor_pts_proj

    def get_all_anchor_pts(self):
        pass

    def init_anchor_boxes(self):

        # Get anchor center points
        self.get_anchor_centers()

        # Get anchor base
        return self.get_anchor_base()

    def gen_anchor_projections(self):

        # Getting width and height scale factors
        self.get_scale_factors()

        # Project anchor centers onto the original image
        anchor_pts_x_proj = self.anchor_pts_x.clone() * self.w_scale_factor
        anchor_pts_y_proj = self.anchor_pts_y.clone() * self.h_scale_factor

        return anchor_pts_x_proj, anchor_pts_y_proj





# TODO: Check get req anc from source code
# def get_anchors(anchor_boxes, gt_bboxes, gt_classes, th=0.45):
#
#     # Get the size and shape parameters
#     batch_size, w_map, h_map, anchors = anchor_boxes.shape


def test_bboxes(bboxes_cfg):

    # Getting test bboxes configuration
    debug = bboxes_cfg["debug"]
    img = bboxes_cfg["img"]
    num_bboxes = bboxes_cfg["num_bboxes"]
    img_size = bboxes_cfg["img_size"]
    min_area = bboxes_cfg["min_area"]
    out_shape = bboxes_cfg["out_shape"]
    anchor_scales = bboxes_cfg["anchor_scales"]
    anchor_ratios = bboxes_cfg["anchor_ratios"]

    gt_bbs = []
    pred_bbs = []

    # Generate bounding boxes
    for n_bboxes in range(num_bboxes):

        # Random generate gt and pred bbox
        gt_bb = gen_dummy_bbox(img_size, min_area)
        pred_bb = gen_dummy_bbox(img_size, min_area)

        # Add to gt and pred lists
        gt_bbs.append(gt_bb)
        pred_bbs.append(pred_bb)

    # Select random bbox
    gt_bb = random.choice(gt_bbs)
    pred_bb = random.choice(pred_bb)

    # Convert lists to numpy arrays
    gt_bb = np.array(gt_bb)
    pred_bb = np.array(pred_bb)

    # Convert numpy array to PyTorch Tensor
    gt_bb = torch.as_tensor(gt_bb)
    pred_bb = torch.as_tensor(pred_bb)

    # Generate anchor center points
    anchor_pts_x, anchor_pts_y = gen_anchor_centers(out_shape)

    # Getting both img and shape width and also height
    img_c, img_w, img_h = img_size
    out_w, out_h = out_shape

    # Generate scale factors (both width and height)
    w_scale_factor = img_w // out_w
    h_scale_factor = img_h // out_h

    # Generate anchor base
    anchor_base = gen_anchor_base(anchor_pts_x, anchor_pts_y,
                                  anchor_scales, anchor_ratios, out_shape)

    # Generate all anchor boxes
    anchor_boxes_all = anchor_base.repeat(img.size(dim=1), 1, 1, 1, 1)

    # Generation projections
    anchor_boxes_proj = project_bboxes(anchor_boxes_all, w_scale_factor,
                                       h_scale_factor, mode='a2p')

    # Get random anchor points
    max_boxes = len(anchor_boxes_proj[0])
    sp_x = random.randint(0, max_boxes-1)
    sp_y = random.randint(0, max_boxes-1)

    # Plot anchor boxes around selected anchor points
    sp = [sp_x, sp_y]

    boxes = anchor_boxes_proj[0][sp[0], sp[1]]

    if debug:
        # Convert PyTorch Tensor img to numpy array
        img = torch.permute(img, (1, 2, 0))
        img = img.numpy()

        # Getting projections
        anchor_pts_x_proj = anchor_pts_x.clone() * w_scale_factor
        anchor_pts_y_proj = anchor_pts_y.clone() * h_scale_factor

        ax = show_grid(img, anchor_pts_x_proj, anchor_pts_y_proj,
                        (anchor_pts_x_proj[sp[0]], anchor_pts_y_proj[sp[1]]))
        display_bbox(ax, boxes)
        plt.show()


def test_proposed_anchors(anchors_cfg):

    gt_bboxes = anchors_cfg["gt_bboxes"]
    img_size = anchors_cfg["img_size"]
    out_size = anchors_cfg["out_size"]

    # Getting bot img and out width and height
    img_c, img_w, img_h = img_size
    out_w, out_h = out_size

    # Generate scale factors (both width and height)
    w_scale_factor = img_w // out_w
    h_scale_factor = img_h // out_h

    # Project gt bboxes onto the feature map
    gt_bboxes_proj = project_bboxes(gt_bboxes,
                                    w_scale_factor,
                                    h_scale_factor,
                                    mode='p2a')

    # Getting positive and negatives anchors
    # p_anchor_idx, n_anchor_idx, gt_conf_scores, \
    #     gt_offsets, gt_class_pos, p_anchor_coords, \
    #     n_anchor_coords, pos_


# debug = True
# num_bboxes = 5
# img_size = (3, 320, 320)
# out_shape = (40, 40)
# min_area = 36
# anchor_scales = [2, 4, 6]
# anchor_ratios = [0.5, 1, 1.5]
# anchor_thresholds = [0.70, 0.35]
# img = torch.zeros(size=img_size).to(torch.uint8)
#
# bboxes_cfg = {
#     "img": img,
#     "num_bboxes": num_bboxes,
#     "img_size": img_size,
#     "out_shape": out_shape,
#     "min_area": min_area,
#     "anchor_scales": anchor_scales,
#     "anchor_ratios": anchor_ratios,
#     "anchor_thresholds": anchor_thresholds,
#     "debug": debug
# }
#
# test_bboxes(bboxes_cfg)


### Testing proposed anchors

# Getting gt boxes and gt classes

# get_anchors()

# def get_anchors(anchor_boxes, gt_bboxes, gt_classes, th=0.45):
# gt_bboxes =
