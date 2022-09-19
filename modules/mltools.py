import albumentations as A
from albumentations.pytorch import ToTensorV2

import torchvision.datasets as datasets
from modules.utils import get_path


def load_dataset(cfg):

    # Getting data workspace
    data_path = get_path('data')

    transform = data_aug_seq(0, cfg.MODEL.IMAGE_SIZE)

    if cfg.DATASET.NAME.lower() == 'gtsrb':

        train = datasets.GTSRB(
            root=data_path,
            transform=transform,
            split='train',
            download=True)

        valid = datasets.GTSRB(
            split='valid',
            transform=transform,
            root=data_path,
            download=True)

        test = datasets.GTSRB(
            split='valid',
            transform=transform,
            root=data_path,
            download=True)

        dataset = {}
        dataset["train"] = train
        dataset["valid"] = valid
        dataset["test"] = test

    else:
        raise ValueError(f"The dataset {cfg.DATASET.NAME} doesn't exists")

    return



def data_aug_seq(sequence_type, img_resize):

    if sequence_type == 0:

        transform = A.Compose(
            [
                A.Resize(width=img_resize, height=img_resize),
                ToTensorV2()
            ]
        )
    elif sequence_type == 1:
        transform = A.Compose(
            [
                A.Resize(width=img_resize, height=img_resize),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2()
            ]
        )

    else:
        raise ValueError(f"sequence type {sequence_type} doesn't exists")

    return transform
