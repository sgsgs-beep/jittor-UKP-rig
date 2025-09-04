import jittor as jt
from jittor import nn
from ocnn.octree import Octree

def octree2voxel(data: jt.Var, octree: Octree, depth: int,
                 nempty: bool = False):
    r''' Converts the input feature to the full-voxel-based representation.
    
    Args:
        data (jt.Var): The input feature.
        octree (Octree): The corresponding octree.
        depth (int): The depth of current octree.
        nempty (bool): If True, :attr:`data` only contains the features of non-empty
            octree nodes.
    '''
    
    # 获取节点的坐标和批次信息
    x, y, z, b = octree.xyzb(depth, nempty)
    
    # 计算体素网格大小
    num = 1 << depth
    channel = data.shape[1]
    
    # 创建全零的体素网格
    vox = jt.zeros((octree.batch_size, num, num, num, channel), dtype=data.dtype)
    
    # 将节点特征分配到体素网格中
    vox[b, x, y, z] = data
    
    return vox


class Octree2Voxel(nn.Module):
    r''' Converts the input feature to the full-voxel-based representation.
    
    Please refer to :func:`octree2voxel` for details.
    '''
    
    def __init__(self, nempty: bool = False):
        super().__init__()
        self.nempty = nempty
    
    def execute(self, data: jt.Var, octree: Octree, depth: int):
        return octree2voxel(data, octree, depth, self.nempty)
    
    def extra_repr(self) -> str:
        return f'nempty={self.nempty}'