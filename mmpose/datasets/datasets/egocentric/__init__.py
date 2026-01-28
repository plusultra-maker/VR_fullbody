from .renderpeople_mixamo_dataset import RenderpeopleMixamoDataset
from .mocap_studio_dataset import MocapStudioDataset
from .synthetic_dataset_smpl import SyntheticSMPLDataset
from .ego_mix_dataset import EgoMixDataset
from .mocap_studio_finetune_dataset import MocapStudioFinetuneDataset
from .eval_dataset import EvalDataset
from .mo2cap2_dataset import Mo2Cap2Dataset
from .global_ego_test_dataset import GlobalEgoTestDataset
from .egopw_finetune_dataset import EgoPWFinetuneDataset
from .mocap_studio_hand_dataset import MocapStudioHandDataset
from .mo2cap2_test_dataset import Mo2Cap2TestDataset
from .my_bedlam_ego_dataset import MyBedlamEgoDataset  # BEDLAM单视角数据集
from .bedlam_dual_view_dataset import BedlamDualViewDataset  # BEDLAM双视角数据集
from .bedlam_dual_view_hand_dataset import BedlamDualViewHandDataset  # BEDLAM双视角+手部数据集
from .bedlam_dual_view_hand_equidistant_dataset import BedlamDualViewHandEquidistantDataset  # BEDLAM双视角+Equidistant数据集

__all__ = [
    'RenderpeopleMixamoDataset', 'MocapStudioDataset', 'SyntheticSMPLDataset', 'EgoMixDataset',
    'MocapStudioFinetuneDataset', 'EvalDataset', 'Mo2Cap2Dataset', 'GlobalEgoTestDataset',
    'EgoPWFinetuneDataset', 'MocapStudioHandDataset', 'Mo2Cap2TestDataset',
    'MyBedlamEgoDataset',  # BEDLAM单视角
    'BedlamDualViewDataset',  # BEDLAM双视角
    'BedlamDualViewHandDataset',  # BEDLAM双视角+手部
    'BedlamDualViewHandEquidistantDataset',  # BEDLAM双视角+Equidistant
]