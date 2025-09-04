# --------------------------------------------------------
# Rig Dataset Loader in thsolver Style
# Based on Octree-based Sparse ConvNet Framework
# --------------------------------------------------------

import torch
from thsolver import Dataset
from ocnn.octree import Points
from ocnn.dataset import CollateBatch

from .utils import ReadRig, Transform  # 假设你写了 ReadRig 类处理 rig 数据集

class RigTransform(Transform):

  def preprocess(self, sample: dict, idx: int):
    xyz = torch.from_numpy(sample['origin_vertices']).float()   # [N, 3]
    skin = torch.from_numpy(sample['skin']).float()             # [N, J]
    joints = sample.get('joints', None)

    # 这里 joints 可选（用于模型辅助训练）
    if joints is not None:
      joints = torch.from_numpy(joints).float()

    # Labels 可加也可不加（如用于 segmentation）
    labels = sample.get('labels', None)
    if labels is not None:
      labels = torch.from_numpy(labels).float().unsqueeze(1)
    else:
      labels = torch.zeros((xyz.shape[0], 1))  # 或 None

    points = Points(xyz, feature=skin, labels=labels)

    # Normalize to [-0.8, 0.8]^3
    bbmin, bbmax = points.bbox()
    points.normalize(bbmin, bbmax, scale=0.8)

    return {'points': points, 'joints': joints}  # 可以根据需要加更多字段


def get_rig_dataset(flags):
  transform = RigTransform(flags)
  read_rig = ReadRig(has_skin=True, has_joints=True)  # 自定义解析器
  collate_batch = CollateBatch(merge_points=True)     # 自动合并多个点云（使用 ocnn 的 CollateBatch）

  dataset = Dataset(
    location=flags.location, 
    filelist=flags.filelist, 
    transform=transform,
    read_file=read_rig,
    take=flags.take
  )
  return dataset, collate_batch
