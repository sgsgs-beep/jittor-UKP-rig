import jittor as jt
from jittor import nn
from typing import List

#from ocnn.octree import Octree
#from ocnn.utils import meshgrid, scatter_add, resize_with_last_val, list2str
#from . import octree_pad, octree_depad

from MyOcnn.MyOctree.MyOctree import MyOctree
from MyOcnn.MyOctree.utils import meshgrid, scatter_add, resize_with_last_val, list2str

def octree_max_pool(data: jt.Var, octree: MyOctree, depth: int,
                   nempty: bool = False, return_indices: bool = False):
    r''' Performs octree max pooling with kernel size 2 and stride 2. '''
    
    if nempty:
        data = octree.octree_pad(data, depth, float('-inf'))
    
    # 重塑数据并沿子节点维度取最大值
    data = data.view(-1, 8, data.shape[1])
    out, indices = data.max(dim=1)
    
    if not nempty:
        out = octree.octree_pad(out, depth-1)
    
    return (out, indices) if return_indices else out

def octree_max_unpool(data: jt.Var, indices: jt.Var, octree: MyOctree,
                     depth: int, nempty: bool = False):
    r''' Performs octree max unpooling. '''
    
    if not nempty:
        data = octree.octree_depad(data, depth)
    
    num, channel = data.shape
    out = jt.zeros((num, 8, channel), dtype=data.dtype)
    
    # 使用高级索引填充数据
    i, k = meshgrid(jt.arange(num), jt.arange(channel), indexing='ij')
    out[i, indices, k] = data
    
    out = out.view(-1, channel)
    if nempty:
        out = octree.octree_depad(out, octree, depth+1)
    
    return out

def octree_avg_pool(data: jt.Var, octree: MyOctree, depth: int,
                   kernel: str, stride: int = 2, nempty: bool = False):
    r''' Performs octree average pooling. '''
    
    neigh = octree.get_neigh(depth, kernel, stride, nempty)
    N1 = data.shape[0]  # 输入节点数
    N2 = neigh.shape[0]  # 输出节点数
    K = neigh.shape[1]   # 邻域大小
    
    # 创建掩码和权重
    mask = neigh >= 0
    val = 1.0 / (mask.sum(dim=1) + 1e-8)
    val = val.repeat(1, K).reshape(-1)
    val = val[mask.reshape(-1)]
    
    # 准备行索引和列索引
    row = jt.arange(N2).repeat(1, K).view(-1)[mask.reshape(-1)]
    col = neigh.view(-1)[mask.reshape(-1)]
    
    # 使用索引操作实现稀疏矩阵乘法
    out = jt.zeros((N2, data.shape[1]), dtype=data.dtype)
    count = jt.zeros((N2, 1), dtype=data.dtype)
    
    # 累加贡献
    out = scatter_add(data[col] * val.unsqueeze(1), row, dim=0, out=out)
    count = scatter_add(val.unsqueeze(1), row, dim=0, out=count)
    
    # 归一化
    out = out / (count + 1e-8)
    return out

def octree_global_pool(data: jt.Var, octree: MyOctree, depth: int,
                      nempty: bool = False):
    r''' Performs octree global average pooling. '''
    
    batch_size = octree.batch_size
    batch_id = octree.batch_id(depth, nempty)
    
    # 计算每个批次的节点数
    ones = jt.ones((data.shape[0], 1), dtype=data.dtype)
    count = scatter_add(ones, batch_id, dim=0, dim_size=batch_size)
    count = count.maximum(1.0)  # 确保至少为1，避免除零
    
    # 求和并归一化
    out = scatter_add(data, batch_id, dim=0, dim_size=batch_size)
    out = out / count
    return out

class OctreePoolBase(nn.Module):
    r''' The base class for octree-based pooling. '''
    
    def __init__(self, kernel_size: List[int], stride: int, nempty: bool = False):
        super().__init__()
        self.kernel_size = resize_with_last_val(kernel_size)
        self.kernel = list2str(self.kernel_size)
        self.stride = stride
        self.nempty = nempty
    
    def extra_repr(self) -> str:
        return f'kernel_size={self.kernel_size}, stride={self.stride}, nempty={self.nempty}'

class OctreeMaxPool(OctreePoolBase):
    r''' Performs octree max pooling. '''
    
    def __init__(self, nempty: bool = False, return_indices: bool = False):
        super().__init__(kernel_size=[2], stride=2, nempty=nempty)
        self.return_indices = return_indices
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        return octree_max_pool(data, octree, depth, self.nempty, self.return_indices)

class OctreeMaxUnpool(OctreePoolBase):
    r''' Performs octree max unpooling. '''
    
    def __init__(self, nempty: bool = False):
        super().__init__(kernel_size=[2], stride=2, nempty=nempty)
    
    def execute(self, data: jt.Var, indices: jt.Var, octree: MyOctree, depth: int):
        return octree_max_unpool(data, indices, octree, depth, self.nempty)

class OctreeGlobalPool(OctreePoolBase):
    r''' Performs octree global pooling. '''
    
    def __init__(self, nempty: bool = False):
        super().__init__(kernel_size=[-1], stride=-1, nempty=nempty)
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        return octree_global_pool(data, octree, depth, self.nempty)

class OctreeAvgPool(OctreePoolBase):
    r''' Performs octree average pooling. '''
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        return octree_avg_pool(data, octree, depth, self.kernel, self.stride, self.nempty)