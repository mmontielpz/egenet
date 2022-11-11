from yacs.config import CfgNode as CN

_C = CN()

# Dataset configuration
_C.DATASET = CN()

_C.DATASET.NAME = "gtsrb"
_C.DATASET.BATCH_SIZE = 32 
_C.DATASET.NUM_WORKERS = 4
_C.DATASET.VALID_SIZE = 0.3

# General model configuration
_C.MODEL = CN()

_C.MODEL.NAME = "ssd"
_C.MODEL.DEVICE = "cuda"
_C.MODEL.IMAGE_SIZE = 224


# Train configuration
_C.SOLVER = CN()
_C.SOLVER.LOSS_FN = "cross"
_C.SOLVER.OPTIMIZER = "adam"
_C.SOLVER.EPOCHS = 10
_C.SOLVER.WD = 5e-1
_C.SOLVER.LR = 1e-4
