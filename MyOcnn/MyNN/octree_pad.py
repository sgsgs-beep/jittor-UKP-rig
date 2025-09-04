import jittor as jt
from MyOcnn.MyOctree import MyOctree

def octree_pad(data: jt.Var, octree: MyOctree, depth: int, val: float = 0.0):
    r''' Pads :attr:`val` to make the number of elements of :attr:`data` equal to
    the octree node number.
    
    Args:
        data (jt.Var): The input tensor with its number of elements equal to the
            non-empty octree node number.
        octree (Octree): The corresponding octree.
        depth (int): The depth of current octree.
        val (float): The padding value. (Default: :obj:`0.0`)
    '''
    
    # 获取非空节点掩码
    mask = octree.nempty_mask(depth)
    
    # 创建全填充张量
    size = (octree.nnum[depth], data.shape[1])  # (总节点数, 通道数)
    out = jt.full(size, val, dtype=data.dtype)
    
    # 将数据填充到非空节点位置
    out = out.assign(data, where=mask)
    return out

def octree_depad(data: jt.Var, octree: Octree, depth: int):
    r''' Reverse operation of :func:`octree_pad`.
    
    Please refer to :func:`octree_pad` for the meaning of the arguments.
    '''
    
    # 获取非空节点掩码
    mask = octree.nempty_mask(depth)
    
    # 提取非空节点的数据
    return data[mask]