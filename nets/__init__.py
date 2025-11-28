from .densenet import densenet121
from .maxvit import *
from .efficientnet import efficientnet_b0
from .mobilenetv3 import mobilenet_v3_small
from .regnet import regnet_y_400mf
from .resnet import resnext50_32x4d,wide_resnet50_2
from .squeezenet import squeezenet1_0
from .swin_transformer import *
from .vision_transformer import *

def nets_factory(net, num_classes):

    if net == 'densenet121':
        model = densenet121(weights=None, num_classes=10)

    elif net == 'efficientnet_b0':
        model = efficientnet_b0(weights=None, num_classes=10)

    elif net == 'maxvit_t':
        model = MaxVit(input_size=(128,128),
        stem_channels=64,
        block_channels=[64, 128, 256, 512],
        block_layers=[2, 2, 5, 2],
        head_dim=32,
        stochastic_depth_prob=0.2,
        partition_size=4,
        num_classes=10)

    elif net == 'mobilenet_v3_small':
        model = mobilenet_v3_small(weights=None, num_classes=10)

    elif net == 'regnet_y_400mf':
        model = regnet_y_400mf(weights=None, num_classes=10)

    elif net == 'resnext50_32x4d':
        model = resnext50_32x4d(weights=None, num_classes=10)

    elif net == 'squeezenet1_0':
        model = squeezenet1_0(weights=None, num_classes=10)

    elif net == 'swin_t':
        model = SwinTransformer(patch_size=[4, 4],
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=[7, 7],
        stochastic_depth_prob=0.2,num_classes=10)

    elif net == 'vit_b_16':
        model = VisionTransformer(128,16,12,12,768,3072,num_classes=10)

    elif net == 'wide_resnet50_2':
        model = wide_resnet50_2(weights=None, num_classes=10)

    else:
        raise ValueError('model %s is not recognized' % net)
    return model

