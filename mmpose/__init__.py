# Copyright (c) OpenMMLab. All rights reserved.
import mmcv

from .version import __version__, short_version
from .core.checkpoint_hook import DualViewCheckpointHook  # ⭐ Import custom checkpoint hook


def digit_version(version_str):
    digit_version = []
    for x in version_str.split('.'):
        if x.isdigit():
            digit_version.append(int(x))
        elif x.find('rc') != -1:
            patch_version = x.split('rc')
            digit_version.append(int(patch_version[0]) - 1)
            digit_version.append(int(patch_version[1]))
    return digit_version


mmcv_minimum_version = '1.3.8'
mmcv_maximum_version = '2.2.0'  # 临时放宽版本限制
mmcv_version = digit_version(mmcv.__version__)


# assert (mmcv_version >= digit_version(mmcv_minimum_version)
#         and mmcv_version <= digit_version(mmcv_maximum_version)), \
#     f'MMCV=={mmcv.__version__} is used but incompatible. ' \
#     f'Please install mmcv>={mmcv_minimum_version}, <={mmcv_maximum_version}.'

# 临时注释掉版本检查，以兼容mmcv 2.x
if mmcv_version < digit_version(mmcv_minimum_version):
    print(f"Warning: MMCV=={mmcv.__version__} is older than recommended minimum {mmcv_minimum_version}")
elif mmcv_version > digit_version(mmcv_maximum_version):
    print(f"Warning: MMCV=={mmcv.__version__} is newer than tested maximum {mmcv_maximum_version}, may have compatibility issues")

__all__ = ['__version__', 'short_version', 'DualViewCheckpointHook']
