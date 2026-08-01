from .cnn6 import CNN6
from .resnet import (
    ResNet10,
    ResNet18,
    ResNet34,
    ResNet50,
    ResNet101,
)
from .efficientnet import (
    EfficientNet_B0,
    EfficientNet_B1,
    EfficientNet_B2,
)
from .ast import ASTModel
from .ssast import SSASTModel
from .dual_axis_ast import DualAxisAST
from .time_only_ast import TimeOnlyAST
from .frequency_only_ast import FrequencyOnlyAST
from .projector import Projector


_backbone_class_map = {
    "cnn6": CNN6,
    "resnet10": ResNet10,
    "resnet18": ResNet18,
    "resnet34": ResNet34,
    "resnet50": ResNet50,
    "resnet101": ResNet101,
    "efficientnet_b0": EfficientNet_B0,
    "efficientnet_b1": EfficientNet_B1,
    "efficientnet_b2": EfficientNet_B2,
    "ast": ASTModel,
    "ssast": SSASTModel,
    "dual_axis_ast": DualAxisAST,
    "time_only_ast": TimeOnlyAST,
    "frequency_only_ast": FrequencyOnlyAST,
}


def get_backbone_class(key):
    if key in _backbone_class_map:
        return _backbone_class_map[key]

    raise ValueError(
        "Invalid backbone: {}. Available backbones: {}".format(
            key,
            list(_backbone_class_map.keys()),
        )
    )

