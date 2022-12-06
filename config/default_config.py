from yacs.config import CfgNode as CN


def calc_fmap_out(fmap_in, ks, stride, padding):
    fmap_out = ((fmap_in - ks + 2 * padding) / 2) + 1
    return int(fmap_out)


def get_block_cfg(num_block, fts, max_fts, min_fts,
                  init_exp_ratio, exp_ratio):

    # Always downsampling
    stride = 2

    # Check if features >= max allowed features
    if fts >= max_fts:
        red_ratio = 1
        red_fts = fts

        # Validate that the number of features is not less than that minimum
        if red_fts <= min_fts:
            red_fts = min_fts

        else:
            red_fts = max_fts
    else:

        # Validate first block
        if num_block == 0:
            exp_ratio = init_exp_ratio
            red_ratio = 1

        else:
            # exp_ratio = 2

            # Get divisible reduction ratio
            if exp_ratio == 1:
                red_ratio = 1

            else:
                red_ratio = exp_ratio // 2

        exp_fts = fts * exp_ratio
        red_fts = exp_fts // red_ratio

        # Validate that the number of maximum features is not exceeded
        if red_fts >= max_fts:
            red_fts = max_fts

    return fts, red_fts, stride, exp_ratio


def get_arch_cfg(img_size, num_anchors, last_fmap_out, min_fts,
                 max_fts, init_exp_ratio, exp_ratio):

    # Set feature map
    feature_map = img_size

    # Create block counter
    num_block = 0

    in_ch = 3

    # Create a dictionary to save the architecture configuration
    arch = []

    while (feature_map // 2) >= last_fmap_out:

        # Get block configuration
        in_ch, out_ch, stride, exp_ratio = get_block_cfg(
            num_block, in_ch, max_fts, min_fts, init_exp_ratio, exp_ratio)

        # Calculate feature map output size
        feature_map = calc_fmap_out(feature_map, 3, stride, 1)

        # Calculate num of anchor boxes
        anchors_per_fmap = (feature_map ** 2) * num_anchors

        # Add block to dictionary
        arch.append([feature_map, anchors_per_fmap,
                     min_fts, exp_ratio, stride, in_ch, out_ch])

        # Update new in channels/ input features
        in_ch = out_ch

        # Count first block
        num_block += 1

    return arch


_C = CN()

# Dataset configuration
_C.DATASET = CN()

_C.DATASET.NAME = "gtsrb"
_C.DATASET.TASK = "C"
_C.DATASET.IMAGE_SIZE = 320
_C.DATASET.NUM_CLASSES = 43
_C.DATASET.BATCH_SIZE = 32
_C.DATASET.NUM_WORKERS = 4
_C.DATASET.VALID_SIZE = 0.3

# Anchors configuration
_C.ANCHORS = CN()

_C.ANCHORS.NUM_ANCHORS = 6

# General model configuration
_C.MODEL = CN()

# Initial model configuration
_C.MODEL.NAME = "ssd"
_C.MODEL.BLOCK_NAME = "lwt"
_C.MODEL.DEVICE = "cuda"
_C.MODEL.INIT_EXP_RATIO = 4
_C.MODEL.EXP_RATIO = 2
_C.MODEL.MAX_FEATURES = 512
_C.MODEL.MIN_FEATURES_RATIO = 4
_C.MODEL.MIN_FEATURES = _C.MODEL.MAX_FEATURES // _C.MODEL.MIN_FEATURES_RATIO
_C.MODEL.FIRST_DET_BLOCK = 4
_C.MODEL.FE_FMAPOUT = 7
_C.MODEL.CLF_FMAPOUT = 2
_C.MODEL.BACKBONE_NAME = "nca"
_C.MODEL.DETECTOR_NAME = "reg"
_C.MODEL.BACKBONE_MODE = True

# Get backbone architecture configuration/structure
arch_cfg = get_arch_cfg(_C.DATASET.IMAGE_SIZE,
                        _C.ANCHORS.NUM_ANCHORS,
                        _C.MODEL.FE_FMAPOUT,
                        _C.MODEL.MIN_FEATURES,
                        _C.MODEL.MAX_FEATURES,
                        _C.MODEL.INIT_EXP_RATIO,
                        _C.MODEL.EXP_RATIO)

# Set backbone configuration
_C.MODEL.BACKBONE_ARCH = arch_cfg

# Train configuration
_C.SOLVER = CN()
_C.SOLVER.LOSS_FN = "cross"
_C.SOLVER.OPTIMIZER = "adam"
_C.SOLVER.EPOCHS = 10
_C.SOLVER.WD = 5e-1
_C.SOLVER.LR = 1e-4
