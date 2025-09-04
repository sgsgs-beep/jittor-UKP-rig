import jittor as jt
from MyOcnn.MyOctree import MyOctree
from MyOcnn.MyOctree.utils import scatter_add

def octree2col(data: jt.Var, octree: MyOctree, depth: int,
               kernel_size: str = '333', stride: int = 1, nempty: bool = False):
    r''' Gathers the neighboring features for convolutions.
    
    Args:
        data (jt.Var): The input data.
        octree (Octree): The corresponding octree.
        depth (int): The depth of current octree.
        kernel_size (str): The kernel shape, choose from :obj:`333`, :obj:`311`, 
            :obj:`131`, :obj:`113`, :obj:`222`, :obj:`331`, :obj:`133`, and
            :obj:`313`.
        stride (int): The stride of neighborhoods (:obj:`1` or :obj:`2`). If the
            stride is :obj:`2`, it always returns the neighborhood of the first
            siblings, and the number of elements of output tensor is
            :obj:`octree.nnum[depth] / 8`.
        nempty (bool): If True, only returns the neighborhoods of the non-empty
            octree nodes.
    '''
    
    # 获取邻域索引
    neigh = octree.get_neigh(depth, kernel_size, stride, nempty)
    
    # 创建输出张量
    size = (neigh.shape[0], neigh.shape[1], data.shape[1])
    out = jt.zeros(size, dtype=data.dtype)
    
    # 提取有效邻域的特征
    valid = neigh >= 0
    out = out.assign(data[neigh], where=valid)  # (N, K, C)
    
    return out

def col2octree(data: jt.Var, octree: MyOctree, depth: int,
               kernel_size: str = '333', stride: int = 1, nempty: bool = False):
    r''' Scatters the convolution features to an octree.
    
    Please refer to :func:`octree2col` for the usage of function parameters.
    '''
    
    # 获取邻域索引
    neigh = octree.get_neigh(depth, kernel_size, stride, nempty)
    
    # 处理有效邻域
    valid = neigh >= 0
    dim_size = octree.nnum_nempty[depth] if nempty else octree.nnum[depth]
    
    # 散射特征到目标位置
    out = scatter_add(data[valid], neigh[valid], dim=0, dim_size=dim_size)
    
    return out