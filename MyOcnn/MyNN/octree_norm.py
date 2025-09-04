import jittor as jt
from jittor import nn, init
from typing import Optional

from MyOcnn.MyOctree.MyOctree import MyOctree
from MyOcnn.MyOctree.utils import scatter_add

# BatchNorm1d 可以直接使用 Jittor 的实现
OctreeBatchNorm = nn.BatchNorm1d

class OctreeGroupNorm(nn.Module):
    r''' An group normalization layer for the octree. '''
    
    def __init__(self, in_channels: int, group: int, nempty: bool = False,
                 min_group_channels: int = 4):
        super().__init__()
        self.eps = 1e-5
        self.nempty = nempty
        self.group = group
        self.in_channels = in_channels
        self.min_group_channels = min_group_channels
        
        # 自动调整分组数
        if self.min_group_channels * self.group > in_channels:
            self.group = in_channels // self.min_group_channels
        
        assert in_channels % self.group == 0, \
            "in_channels must be divisible by group"
        self.channels_per_group = in_channels // self.group
        
        # 初始化参数
        self.weights = jt.zeros((1, in_channels))
        self.bias = jt.zeros((1, in_channels))
        # self.weights = jt.init.uniform((1, in_channels))
        # self.bias = jt.init.uniform((1, in_channels))
        #self.weights = nn.Parameter(jt.Var((1, in_channels)), requires_grad=True)
        #self.bias = nn.Parameter(jt.Var((1, in_channels)), requires_grad=True)
        self.weights = init.constant_(self.weights, 1.0)
        self.weights.requires_grad = True
        self.bias = init.constant_(self.bias, 0.0)
        self.bias.requires_grad = True

        #self.reset_parameters()
    
    def reset_parameters(self):
        init.constant_(self.weights, 1.0)
        init.constant_(self.bias, 0.0)
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        batch_size = octree.batch_size
        batch_id = octree.batch_id(depth, self.nempty)
        
        # 计算每个批次的元素数量
        ones = jt.ones((data.shape[0], 1), dtype=data.dtype)
        count = scatter_add(ones, batch_id, dim=0, dim_size=batch_size)
        count = count * self.channels_per_group  # 每组元素数量
        inv_count = 1.0 / (count + self.eps)     # 避免除以零
        
        # 计算均值
        mean = scatter_add(data, batch_id, dim=0, dim_size=batch_size) * inv_count
        mean = self._adjust_for_group(mean)
        #out = data - mean[batch_id]
        out = data - jt.index_select(mean, 0, batch_id)
        
        # 计算方差
        var = scatter_add(out**2, batch_id, dim=0, dim_size=batch_size) * inv_count
        var = self._adjust_for_group(var)
        inv_std = 1.0 / jt.sqrt(var + self.eps)
        out = out * jt.index_select(inv_std,0,batch_id)#inv_std[batch_id]
        
        # 应用缩放和平移
        out = out * self.weights + self.bias
        return out
    
    def _adjust_for_group(self, tensor: jt.Var):
        r''' Adjust the tensor for the group. '''
        if self.channels_per_group > 1:
            tensor = (tensor.view(-1, self.group, self.channels_per_group)
                        .sum(-1, keepdims=True)
                        .repeat(1, 1, self.channels_per_group)
                        .view(-1, self.in_channels))
        return tensor
        #sum(2, keepdims=True)
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, group={self.group}, '
                f'nempty={self.nempty}, min_group_channels={self.min_group_channels}')

class OctreeInstanceNorm(OctreeGroupNorm):
    r''' An instance normalization layer for the octree. '''
    
    def __init__(self, in_channels: int, nempty: bool = False):
        super().__init__(in_channels=in_channels, group=in_channels, 
                         nempty=nempty, min_group_channels=1)
    
    def extra_repr(self) -> str:
        return f'in_channels={self.in_channels}, nempty={self.nempty}'

class OctreeNorm(nn.Module):
    r''' A normalization layer for the octree. It encapsulates octree-based batch,
    group and instance normalization.
    '''
    
    def __init__(self, in_channels: int, norm_type: str = 'batch_norm',
                 group: int = 32, min_group_channels: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.norm_type = norm_type
        self.group = group
        self.min_group_channels = min_group_channels
        
        if self.norm_type == 'batch_norm':
            self.norm = nn.BatchNorm1d(in_channels)
        elif self.norm_type == 'group_norm':
            self.norm = OctreeGroupNorm(in_channels, group, min_group_channels=min_group_channels)
        elif self.norm_type == 'instance_norm':
            self.norm = OctreeInstanceNorm(in_channels)
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")
    
    def execute(self, x: jt.Var, octree: Optional[MyOctree] = None,
               depth: Optional[int] = None):
        if self.norm_type == 'batch_norm':
            return self.norm(x)
        elif self.norm_type in ['group_norm', 'instance_norm']:
            if octree is None or depth is None:
                raise ValueError("octree and depth must be provided for group/instance norm")
            return self.norm(x, octree, depth)
        else:
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")