MAP_GTSRB_CLASS_NAMES = {
    'Speed limit (20km/h)': 0,
    'Speed limit (30km/h)': 1,
    'Speed limit (50km/h)': 2,
    'Speed limit (60km/h)': 3,
    'Speed limit (70km/h)': 4,
    'Speed limit (80km/h)': 5,
    'End of speed limit (80km/h)': 6,
    'Speed limit (100km/h)': 7,
    'Speed limit (120km/h)': 8,
    'No passing': 9,
    'No passing for vehicles over 3.5 tons': 10,
    'Right-of-way at the next intersection': 11,
    'Priority road': 12,
    'Yield': 13,
    'Stop': 14,
    'No vehicles': 15,
    'Vehicles over > 3.5 metric tons prohibited': 16,
    'No entry': 17,
    'General caution': 18,
    'Dangerous curve to the left': 19,
    'Dangerous curve to the right': 20,
    'Double curve': 21,
    'Bumpy road': 22,
    'Slippery road': 23,
    'Road narrows on the right': 24,
    'Road work': 25,
    'Traffic signals': 26,
    'Pedestrians': 27,
    'Children crossing': 28,
    'Bicycles crossing': 29,
    'Beware of ice/snow': 30,
    'Wild animals crossing': 31,
    'End of all speed and passing limits': 32,
    'Turn right ahead': 33,
    'Turn left ahead': 34,
    'Ahead only': 35,
    'Go straight or right': 36,
    'Go straight or left': 37,
    'Keep right': 38,
    'Keep left': 39,
    'Roundabout mandatory': 40,
    'End of no passing': 41,
    'End of no passing by vehicles over 3.5 metric tons': 42
}


MAP_GTSRB_CLASS_IDS = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
    9: 'No passing',
    10: 'No passing for vehicles over 3.5 tons',
    11: 'Right-of-way at the next intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Vehicles over > 3.5 metric tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',
    32: 'End of all speed and passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 metric tons'
}


MAP_LISA_CLASS_NAMES = {
    'addedLane': 0,
    'dip': 1,
    'doNotPass': 2,
    'intersection': 3,
    'keepRight': 4,
    'laneEnds': 5,
    'merge': 6,
    'noLeftTurn': 7,
    'noRightTurn': 8,
    'pedestrianCrossing': 9,
    'rampSpeedAdvisory20': 10,
    'rampSpeedAdvisory45': 11,
    'rampSpeedAdvisory50': 12,
    'rampSpeedAdvisoryUrdbl': 13,
    'rightLaneMustTurn': 14,
    'school': 15,
    'schoolSpeedLimit25': 16,
    'signalAhead': 17,
    'slow': 18,
    'speedLimit25': 19,
    'speedLimit35': 20,
    'speedLimit40': 21,
    'speedLimit45': 22,
    'speedLimit50': 23,
    'speedLimit55': 24,
    'speedLimit65': 25,
    'speedLimitUrdbl': 26,
    'stop': 27,
    'stopAhead': 28,
    'truckSpeedLimit55': 29,
    'turnLeft': 30,
    'turnRight': 31,
    'yield': 32,
    'yieldAhead': 33,
    'zoneAhead45': 34
}

MAP_LISA_CLASS_IDS = {
    0: 'addedLane',
    1: 'dip',
    2: 'doNotPass',
    3: 'intersection',
    4: 'keepRight',
    5: 'laneEnds',
    6: 'merge',
    7: 'noLeftTurn',
    8: 'noRightTurn',
    9: 'pedestrianCrossing',
    10: 'rampSpeedAdvisory20',
    11: 'rampSpeedAdvisory45',
    12: 'rampSpeedAdvisory50',
    13: 'rampSpeedAdvisoryUrdbl',
    14: 'rightLaneMustTurn',
    15: 'school',
    16: 'schoolSpeedLimit25',
    17: 'signalAhead',
    18: 'slow',
    19: 'speedLimit25',
    20: 'speedLimit35',
    21: 'speedLimit40',
    22: 'speedLimit45',
    23: 'speedLimit50',
    24: 'speedLimit55',
    25: 'speedLimit65',
    26: 'speedLimitUrdbl',
    27: 'stop',
    28: 'stopAhead',
    29: 'truckSpeedLimit55',
    30: 'turnLeft',
    31: 'turnRight',
    32: 'yield',
    33: 'yieldAhead',
    34: 'zoneAhead45'
}


def mapper_classes(dataset_name, map_type, id):

    if dataset_name.lower() == 'gtsrb':

        # Map by class id
        if map_type.lower() == 'id':
            class_name = MAP_GTSRB_CLASS_IDS[id]

        # Map by class name
        elif map_type.lower() == 'name':
            class_name = MAP_GTSRB_CLASS_NAMES[id]

        else:
            raise ValueError(f"{map_type} doesn't exists")

    elif dataset_name.lower() == 'lisac' or dataset_name.lower() == 'lisad':

        # Map by class id
        if map_type.lower() == 'id':
            class_name = MAP_LISA_CLASS_IDS[id]

        # Map by class name
        elif map_type.lower() == 'name':
            class_name = MAP_LISA_CLASS_NAMES[id]

        else:
            raise ValueError(f"{map_type} doesn't exists")
    else:
        raise ValueError(f"{dataset_name} doesn't exists")

    return class_name
