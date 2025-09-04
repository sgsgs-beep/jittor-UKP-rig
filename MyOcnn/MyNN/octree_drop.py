import jittor as jt
from jittor import nn
from typing import Optional
from ocnn.octree import Octree  # 假设 Octree 类已适配 Jittor

class OctreeDropPath(nn.Module):
    r'''Drop paths (Stochastic Depth) per sample when applied in main path of 
    residual blocks, following the logic of :func:`timm.models.layers.DropPath`.

    Args:
        drop_prob (int): The probability of drop paths.
        nempty (bool): Indicate whether the input data only contains features of the
            non-empty octree nodes or not.
        scale_by_keep (bool): Whether to scale the kept features proportionally.
    '''

    def __init__(self, drop_prob: float = 0.0, nempty: bool = False,
                scale_by_keep: bool = True):
        super().__init__()

        self.drop_prob = drop_prob
        self.nempty = nempty
        self.scale_by_keep = scale_by_keep

    def execute(self, data: jt.Var, octree: Octree, depth: int,
               batch_id: Optional[jt.Var] = None):
        r''''''

        if self.drop_prob <= 0.0 or not self.is_training():
            return data

        batch_size = octree.batch_size
        keep_prob = 1 - self.drop_prob
        
        # 生成随机张量
        rnd_tensor = jt.rand(batch_size, 1, dtype=data.dtype)
        rnd_tensor = jt.floor(rnd_tensor + keep_prob)
        
        # 缩放保留的特征
        if keep_prob > 0.0 and self.scale_by_keep:
            rnd_tensor /= keep_prob

        # 获取批次ID
        if batch_id is None:
            batch_id = octree.batch_id(depth, self.nempty)
        
        # 应用丢弃掩码
        drop_mask = rnd_tensor[batch_id]
        output = data * drop_mask
        return output

    def extra_repr(self) -> str:
        return ('drop_prob={:.4f}, nempty={}, scale_by_keep={}').format(
                self.drop_prob, self.nempty, self.scale_by_keep)