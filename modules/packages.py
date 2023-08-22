import pathmagic

import os  # noqa
import gc
import sys  # noqa
import math
import torch
import random
import logging  # noqa
import argparse  # noqa
import pathlib  # noqa
import pickle

import pandas as pd  # noqa
import numpy as np
import shutil  # noqa
import cv2  # noqa

import albumentations as A

import torch.nn as nn
import torch.cuda as cuda
import torch.optim as optim

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

from os import path
from tqdm import tqdm
from types import MethodType  # noqa
from sklearn.model_selection import train_test_split  # noqa
from torch.utils.data import DataLoader
from albumentations.pytorch import ToTensorV2
from balanced_loss import Loss


assert pathmagic
