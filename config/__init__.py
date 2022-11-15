from .default_config import _C as cfg
from .map_classes import mapper_classes as map_class
from .map_classes import MAP_LISA_CLASS_NAMES as map_lisa_class_by_name
from .map_classes import MAP_LISA_CLASS_IDS as map_lisa_class_by_id
from .map_classes import MAP_GTSRB_CLASS_NAMES as map_gtsrb_class_by_name
from .map_classes import MAP_GTSRB_CLASS_IDS as map_gtsrb_class_by_id
from .hooks import HOOKS as hooks

assert cfg
assert map_class
assert map_lisa_class_by_name
assert map_lisa_class_by_id
assert map_gtsrb_class_by_name
assert map_gtsrb_class_by_id
assert hooks
