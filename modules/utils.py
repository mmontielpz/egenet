import pathmagic

import os
import sys
import torch
import shutil
import pathlib
import logging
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
           '%(asctime)-15s:%(levelname)s:%(module)s.py:%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def get_model_info(model_cfg=None, model=None):

    # Set model configuration
    if not model_cfg:

        # Read model configuration
        model = pkl(model, model_cfg)

    else:

        # Set model configuration
        model.MODEL.INIT_EXP_RATIO = model_cfg["init_exp_ratio"]
        model.MODEL.EXP_RATIO = model_cfg["exp_ratio"]
        model.MODEL.MAX_FEATURES = model_cfg["max_fts"]
        model.MODEL.MIN_FEATURES_RATIO = model_cfg["min_fts_ratio"]
        model.MODEL.ENCODED_BLOCKS = model_cfg["encoded_blocks"]
        model.MODEL.ENCODER_FMAPOUT = model_cfg["encoder_fmapout"]

    return model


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


class AnchorGenerator:

    def __init__(self,
                 batch_size,
                 img_size,
                 out_size,
                 anchor_shapes,
                 anchor_sizes,
                 anchor_max_h):

        self.batch_size = batch_size
        self.out_size = out_size
        self.out_w = list(out_size)[0]
        self.out_h = list(out_size)[1]
        self.img_w = img_size.shape[1]
        self.img_h = img_size.shape[2]
        self.anchor_shapes = anchor_shapes
        self.anchor_sizes = anchor_sizes
        self.anchor_max_h = anchor_max_h

        self.anchor_boxes = self.init_anchor_boxes()

    def get_anchor_centers(self):

        # Calculate anchor points for both axis x and y
        self.anchor_pts_x = torch.arange(0, self.out_w) + 0.5
        self.anchor_pts_y = torch.arange(0, self.out_h) + 0.5

    def get_scale_factors(self):

        # Calculate scale factors for both width and height
        self.w_scale_factor = self.img_w // self.out_w
        self.h_scale_factor = self.img_h // self.out_h

    def get_anchor_base(self, batch_size):

        # Get num of anchor boxes
        num_anchor_boxes = len(self.anchor_sizes) * len(self.anchor_shapes)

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
                for i, size in enumerate(self.anchor_sizes):
                    for j, shape in enumerate(self.anchor_shapes):

                        # Check shape type
                        if shape.lower() == 'square':

                            # Get width and height
                            w = np.sqrt(size) / self.img_w
                            h = np.sqrt(size) / self.img_h

                        elif shape.lower() == 'rectangle':

                            # Get width and height
                            w = np.sqrt(size) / self.img_w
                            # h_ratio = self.anchor_max_h / np.sqrt(size)
                            # h_ratio = np.sqrt(size) / self.anchor_max_h
                            h = np.sqrt(size * 2) / self.img_h

                        else:
                            raise ValueError("{shape.lower()} anchor design doesn't exists")

                        # Getting anchor coordinates
                        x_min = xc - (w / 2)
                        y_min = yc - (h / 2)
                        x_max = xc + (w / 2)
                        y_max = yc + (h / 2)

                        # Add new anchor box
                        anchor_boxes[anchor_idx, :] = torch.Tensor(
                            [x_min, y_min, x_max, y_max])

                        # Create new idx
                        anchor_idx += 1

                # Set anchor boxes to anchor base
                anchor_base[:, ix, jx, :] = ops.clip_boxes_to_image(
                    anchor_boxes, size=self.out_size)

        # Generate all anchor boxes
        return anchor_base.repeat(batch_size, 1, 1, 1, 1)

    def get_bboxes_projection(self, anchor_boxes=None,
                              w_scale_factor=None,
                              h_scale_factor=None,
                              mode=None):
        assert mode in ['a2p', 'p2a']

        batch_size = anchor_boxes.size(dim=0)
        proj_bboxes = anchor_boxes.clone().reshape(batch_size, -1, 4)

        # Indicating padded bboxes
        invalid_bbox_mask = (proj_bboxes == -1)

        if mode.lower() == 'a2p':
            # Activation map to pixel img
            proj_bboxes[:, :, [0, 2]] *= w_scale_factor
            proj_bboxes[:, :, [1, 3]] *= h_scale_factor

        elif mode.lower() == 'p2a':
            # Pixel image to activation map
            proj_bboxes[:, :, [0, 2]] /= w_scale_factor
            proj_bboxes[:, :, [1, 3]] /= h_scale_factor

        else:
            raise ValueError(f"{mode.lower()} mode doesn't exists")

        # Fill padded bboxes back with -1
        proj_bboxes.masked_fill_(invalid_bbox_mask, -1)
        return proj_bboxes.resize_as_(anchor_boxes)

    def get_random_anchor_pts(self, mode):

        # Getting bboxes projection
        proj_bboxes = self.get_bboxes_projection(
            self.anchor_boxes, self.w_scale_factor, self.h_scale_factor, mode)

        # Get random anchor points
        max_boxes = len(proj_bboxes[0])

        # Generate point coordinates for both x and y axis
        anchor_point_x = random.randint(0, max_boxes-1)
        anchor_point_y = random.randint(0, max_boxes-1)

        # Generation anchor centers projection
        anchor_pts_x_proj, anchor_pts_y_proj = self.gen_anchor_projections()

        # Create anchor centers points to project anchor
        anchor_pts_proj = (anchor_pts_x_proj[anchor_point_x],
                           anchor_pts_y_proj[anchor_point_y])
        # Select an anchor box
        return proj_bboxes[0][anchor_point_x, anchor_point_y], anchor_pts_proj

    def get_all_anchor_pts(self):
        pass

    def init_anchor_boxes(self):

        # Get scale factors
        self.get_scale_factors()

        # Get anchor center points
        self.get_anchor_centers()

        # Get anchor base
        return self.get_anchor_base(self.batch_size)

    def gen_anchor_projections(self):

        # Getting width and height scale factors
        self.get_scale_factors()

        # Project anchor centers onto the original image
        anchor_pts_x_proj = self.anchor_pts_x.clone() * self.w_scale_factor
        anchor_pts_y_proj = self.anchor_pts_y.clone() * self.h_scale_factor

        return anchor_pts_x_proj, anchor_pts_y_proj

    def get_iou_mat(self, batch_size, anchor_boxes, gt_bboxes):

        # Flatten anchor boxes
        anchor_boxes_flat = anchor_boxes.reshape(batch_size, -1, 4)

        # Get total anchor boxes for a single image
        tot_anchor_boxes = anchor_boxes_flat.size(dim=1)

        # Create a placeholder to compute IoUs amongst the boxes
        ious_mat = torch.zeros((batch_size, tot_anchor_boxes,
                                gt_bboxes.size(dim=1)))

        # Compute IoU of the anchor boxes with the gt bboxes for all the images
        for i in range(batch_size):
            gt_bbox = gt_bboxes[i]
            anchor_boxes = anchor_boxes_flat[i]

            ious_mat[i, :] = ops.box_iou(anchor_boxes, gt_bbox.unsqueeze(0))

        return ious_mat

    def calc_gt_offsets(self, pos_anchor_coords, gt_bbox_mapping):

        pos_anchor_coords = ops.box_convert(pos_anchor_coords,
                                            in_fmt='xyxy', out_fmt='cxcywh')
        gt_bbox_mapping = ops.box_convert(gt_bbox_mapping,
                                          in_fmt='xyxy', out_fmt='cxcywh')

        gt_cx, gt_cy, gt_w, gt_h = gt_bbox_mapping[:, 0], gt_bbox_mapping[:, 1],\
            gt_bbox_mapping[:, 2], gt_bbox_mapping[:, 3]

        anchor_cx, anchor_cy, anchor_w, anchor_h = pos_anchor_coords[:, 0],\
            pos_anchor_coords[:, 1], pos_anchor_coords[:, 2], pos_anchor_coords[:, 3]

        # Calculating the offset
        tx = (gt_cx - anchor_cx) / anchor_w
        ty = (gt_cy - anchor_cy) / anchor_h
        tw = torch.log(gt_w / anchor_w)
        th = torch.log(gt_h / anchor_h)

        return torch.stack([tx, ty, tw, th], dim=-1)

    def get_anchors(self, anchor_boxes, gt_bboxes, gt_classes, anchor_th=0.45):

        # Get the size and shape parameters
        batch_size, w_map, h_map, anchors, _ = anchor_boxes.shape

        # Get total number of anchor boxes in a single image
        tot_anchor_boxes = anchors * w_map * h_map

        # Get the IoU matrix which contains IoU of every anchor box against all
        # the ground truth bboxes in an image
        iou_mat = self.get_iou_mat(batch_size, anchor_boxes, gt_bboxes)

        # For every ground truth bbox in an image, find the iou with the anchor
        # box which it overlaps the most
        max_iou_per_gt_box, _ = iou_mat.max(dim=1, keepdim=True)

        # Get Positive Anchor Boxes

        # Condition 1: the anchor box with the max iou for every gt bbox
        positive_anchor_mask = torch.logical_and(iou_mat == max_iou_per_gt_box,
                                                 max_iou_per_gt_box > 0)

        # Condition 2: anchor boxes with iou above a threshold with any of the
        # gt bboxes
        positive_anchor_mask = torch.logical_or(positive_anchor_mask,
                                                iou_mat > anchor_th)

        # Get separate indices in the batch
        positive_anchor_idx_sep = torch.where(positive_anchor_mask)[0]

        # Combine all the batches and get the idxs of the +ve anchor boxes
        positive_anchor_mask = positive_anchor_mask.flatten(start_dim=0,
                                                            end_dim=1)
        positive_anchor_idx = torch.where(positive_anchor_mask)[0]

        # For every anchor box, get the iou and the idx of the gt bbox it
        # overlaps with the most
        max_iou_per_anchor, max_iou_per_anchor_idx = iou_mat.max(dim=-1)
        max_iou_per_anchor = max_iou_per_anchor.flatten(start_dim=0, end_dim=1)

        # Get iou scores of the +ve anchor boxes
        gt_conf_scores = max_iou_per_anchor[positive_anchor_idx]

        # Get gt classes of the +ve anchor boxes

        # Expand gt classes to map against every anchor box
        gt_classes_expand = gt_classes.view(batch_size, 1, 1).expand(batch_size, tot_anchor_boxes, 1)

        # For every anchor box, consider only the class of the gt bbox it
        # overlaps with the most
        gt_class = torch.gather(gt_classes_expand, -1, max_iou_per_anchor_idx.unsqueeze(-1)).squeeze(-1)

        # Combine all the batches and get the mapped classes of the +ve anchor
        # boxes
        gt_class = gt_class.flatten(start_dim=0, end_dim=1)
        gt_class_pos = gt_class[positive_anchor_idx]

        # Get bbox coordinates of the +ve anchor boxes

        # Expand all the gt bboxes to map against every anchor box
        gt_bboxes_expand = gt_bboxes.view(batch_size, 1, 1, 4).expand(batch_size, tot_anchor_boxes, 1, 4)

        # For every anchor box, consider only the coordinates of the gt bbox it
        # overlaps with the most
        gt_bboxes = torch.gather(gt_bboxes_expand, -2, max_iou_per_anchor_idx.reshape(batch_size, tot_anchor_boxes, 1, 1).repeat(1, 1, 1, 4))

        # Combine al the batches and get the mapped gt bbox coordinates of the
        # +ve anchor boxes
        gt_bboxes = gt_bboxes.flatten(start_dim=0, end_dim=2)
        gt_bboxes_pos = gt_bboxes[positive_anchor_idx]

        # Get coordinates of +ve anchor boxes

        # Flatten all the anchor boxes
        anchor_boxes_flat = anchor_boxes.flatten(start_dim=0, end_dim=-2)
        positive_anchor_coords = anchor_boxes_flat[positive_anchor_idx]

        # Calculate gt offsets
        gt_offsets = self.calc_gt_offsets(positive_anchor_coords, gt_bboxes_pos)

        # get -ve anchors

        # condition: select the anchor boxes with max iou less than the
        # threshold
        negative_anchor_mask = (max_iou_per_anchor < anchor_th)
        negative_anchor_idx = torch.where(negative_anchor_mask)[0]

        # Sample -ve samples to match the +ve samples
        negative_anchor_idx = negative_anchor_idx[
            torch.randint(0, negative_anchor_idx.shape[0],
                          (positive_anchor_idx.shape[0], ))]

        negative_anchor_coords = anchor_boxes_flat[negative_anchor_idx]

        anchors = {
            "gt_scores": gt_conf_scores,
            "gt_offsets": gt_offsets,
            "gt_class_pos": gt_class_pos,
            "positive_anchor_idx": positive_anchor_idx,
            "positive_anchor_coords": positive_anchor_coords,
            "negative_anchor_idx": negative_anchor_idx,
            "negative_anchor_coords": negative_anchor_coords,
            "positive_anchor_idx_sep": positive_anchor_idx_sep
        }

        return anchors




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
