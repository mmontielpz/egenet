import cv2
import random
import numpy as np

from numpy.linalg import norm


def gen_shadow_coordinates(img_shape, n_shadows, rec_roi, shadow_dim):

    vertices_list = []
    x1 = rec_roi[0]
    y1 = rec_roi[1]
    x2 = rec_roi[2]
    y2 = rec_roi[3]

    for idx in range(n_shadows):
        vertex = []

        for dim in range(shadow_dim):
            vertex.append((random.randint(x1, x2), random.randint(y1, y2)))

        vertices = np.array([vertex], dtype=np.int32)
        vertices_list.append(vertices)

    return vertices_list


def shadow_process(img, n_shadows, x1, y1, x2, y2, shadow_dim):

    # Apply img conversion
    img_hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)

    # Create a mask
    mask = np.zeros_like(img)

    # Get img shape
    img_shape = img.shape

    # Getting list of shadow vertices
    vertices_list = gen_shadow_coordinates(img_shape, n_shadows,
                                           (x1, y1, x2, y2), shadow_dim)

    for vertices in vertices_list:
        # Adding all shadow polygons on empty mask, single 255 denotes only red
        # channel
        cv2.fillPoly(mask, vertices, 255)

    # if red channel is hot, image's "Lightness" channel's brightness is
    # lowered
    img_hls[:, :, 1][mask[:, :, 0] == 255] = img_hls[:, :, 1][mask[:, :, 0] == 255] * 0.5

    # Convert HLS to RGB
    img_rgb = cv2.cvtColor(img_hls, cv2.COLOR_HLS2RGB)

    return img_rgb


def add_shadow(img, n_shadows, rec_roi=(-1, -1, -1, -1), shadow_dim=5):

    # Valid number of shadows
    if not n_shadows >= 1 and n_shadows <= 10:
        raise ValueError("only 1-10 shadows can be introduced in an image")

    # Valid shadow dimensions
    if not shadow_dim >= 3 and shadow_dim <= 10:
        raise ValueError("polygons with dim < 3 does not exist and > 10 take time to plot")

    # Check if rec roi is default
    if rec_roi == (-1, -1, -1, -1):
        x1 = 0
        y1 = img.shape[0] // 2
        x2 = img.shape[1]
        y2 = img.shape[0]

    elif x1 == -1 or y1 == -1 or x2 == -1 or y2 == -1 or x2 <= x1 or y2 <= y1:
        raise ValueError("Rectangular ROI dimensions are not valid")

    img_shadow = shadow_process(img, n_shadows, x1, y1, x2, y2, shadow_dim)

    return img_shadow


def get_brightness(img):

    if len(img.shape) == 3:
        # Only works for RGB or BGR imgs
        # Create brightness with euclidean norm
        return np.average(norm(img, axis=2)) / np.sqrt(3)
    else:
        return np.average(img)


def adjust_contrast_brightness(img, type_contrast, contrast: float = 1.0, brightness: int = 0):
    invalid_brightness = False

    # Change img type to uint8
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    # Estimate img brightness
    img_brightness = get_brightness(img)
    img_brightness = round(img_brightness)

    brightness = int(round(255*(1-contrast)/2))

    if img_brightness > 255 or img_brightness < 0:
        invalid_brightness = True
        contrast = 1

    if brightness > img_brightness:
        contrast = contrast * 2

    # Increase/Decrease brightness
    brightness = 0
    if type_contrast.lower() == "darkness":
        brightness -= int(round(255*(1-contrast)/2))

    elif type_contrast.lower() == "brightness":
        brightness += int(round(255*(1-contrast)/2))

    else:
        raise ValueError(f'{type_contrast} incorrect type contrast')

    # Create shallow copy
    img_tmp = img.copy()

    # Compute new contrast and brightness
    img_tmp = cv2.addWeighted(img_tmp, contrast, img_tmp, 0, brightness)

    # Estimate tmp img brightness
    img_tmp_brightness = get_brightness(img_tmp)
    img_tmp_brightness = round(img_tmp_brightness)
    del img_tmp

    # Increase brightness
    brightness = 0
    if type_contrast.lower() == "darkness":

        # Validate if new img brightness it is appropriate
        if abs(brightness) < img_brightness and img_tmp_brightness > 0:
            brightness -= int(round(255*(1-contrast)/2))
        else:
            invalid_brightness = True
            contrast = 1

    elif type_contrast.lower() == "brightness":

        # Validate if new img brightness it is appropriate
        if abs(brightness) < 255 and img_tmp_brightness < 255:
            brightness += int(round(255*(1-contrast)/2))
        else:
            invalid_brightness = True
            contrast = 1
    else:
        raise ValueError(f'{type_contrast} incorrect type contrast')

    if not invalid_brightness:
        img = cv2.addWeighted(img, contrast, img, 0, brightness)

    # Return to float
    img = cv2.normalize(img, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    return img


def add_darken(img, darkness_coeff=-1):

    if darkness_coeff != -1:

        # Valid darkness coefficient
        if darkness_coeff < 0.0 or darkness_coeff > 0.8:
            raise ValueError("darkness coefficient can only be between 0.0 to 0.8")

    if darkness_coeff == -1:
        darkness_coeff = random.uniform(0, 0.5)

    img_rgb = adjust_contrast_brightness(img, 'darkness', darkness_coeff)

    return img_rgb


def add_brighten(img, brightness_coeff=-1):

    if brightness_coeff != -1:

        # Valid darkness coefficient
        if brightness_coeff < 0.0 or brightness_coeff > 0.8:
            raise ValueError("darkness coefficient can only be between 0.0 to 0.8")

    if brightness_coeff == -1:
        brightness_coeff = random.uniform(0, 0.5)

    img_rgb = adjust_contrast_brightness(img, 'brightness', brightness_coeff)

    return img_rgb
