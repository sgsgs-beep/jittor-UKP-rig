import jittor as jt
from jittor import nn
from typing import List, Optional
from jittor.sparse import SparseVar


from MyOcnn.MyOctree.MyOctree import MyOctree

def octree_nearest_pts(data: jt.Var, octree: MyOctree, depth: int,
                       pts: jt.Var, nempty: bool = False,
                       bound_check: bool = False):
    ''' The nearest-neighbor interpolatation with input points. '''
    
    nnum = octree.nnum_nempty[depth] if nempty else octree.nnum[depth]
    assert data.shape[0] == nnum, f'Input data shape {data.shape[0]} != expected {nnum}'
    
    idx = octree.search_xyzb(pts, depth, nempty)
    valid = idx > -1
    
    if bound_check:
        bound = (pts[:, :3] >= 0) & (pts[:, :3] < 2**depth)
        # bound = (pts[:, :3] >= 0).logical_and(pts[:, :3] < 2**depth)
        bound = jt.all(bound,1)
        valid = valid & bound
    
    out = jt.zeros((pts.shape[0], data.shape[1]), dtype=data.dtype)
    out[valid] = jt.index_select(data,0,idx[valid])
    return out

def octree_linear_pts(data: jt.Var, octree: MyOctree, depth: int,
                      pts: jt.Var, nempty: bool = False,
                      bound_check: bool = False):
    ''' Linear interpolatation with input points. '''
    
    nnum = octree.nnum_nempty[depth] if nempty else octree.nnum[depth]
    assert data.shape[0] == nnum, f'Input data shape {data.shape[0]} != expected {nnum}'
    
    # 1. 定义8个邻接点网格
    grid = jt.array([
        [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
        [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
    ], dtype=pts.dtype)
    
    # 2. 计算整数部分和小数部分
    xyzf = pts[:, :3] - 0.5   # 值定义在体素中心
    xyzi = jt.floor(xyzf)     # 整数部分 (N, 3)
    frac = xyzf - xyzi        # 小数部分 (N, 3)
    
    # 3. 生成所有8个邻接点坐标
    xyzn = jt.unsqueeze(xyzi,1) + grid  # (N, 8, 3)
    xyzn = xyzn.view(-1, 3)  # (8*N, 3)
    batch = jt.unsqueeze(pts[:, 3],1)
    batch = batch.repeat(1,8)
    batch = batch.view(-1, 1)  
    all_pts = jt.concat([xyzn, batch], dim=1)  # (8*N, 4)
    
    # 4. 搜索邻接点索引
    idx = octree.search_xyzb(all_pts, depth, nempty)
    valid = idx > -1
    
    # 5. 边界检查
    if bound_check:
        bound = (xyzn >= 0) & (xyzn < 2**depth)
        bound = jt.all(bound, 1)
        valid = valid & bound
    idx = idx[valid]
    
    # 6. 计算权重
    frac = (1.0 - grid) - jt.unsqueeze(frac,1)  # (8, 3) - (N, 1, 3) -> (N, 8, 3)
    weight = jt.prod(frac,2).abs().view(-1)  # (8*N)
    weight = weight[valid]
    
    # 7. 重新组织索引和权重
    npt = pts.shape[0]
    ids = jt.arange(end = npt)
    ids = jt.unsqueeze(ids, 1).repeat(1, 8).view(-1)  # (8*N)
    ids = ids[valid]
    indices = jt.stack([ids, idx], dim=0).int32  # 

    h = data.shape[0]
    shape = jt.NanoVector([npt, h,])
    mat = SparseVar(indice = indices, values = weight, shape = shape)
    output = jt.sparse.spmm(mat, data)  
    ones = jt.ones((h,1), dtype=data.dtype)
    norm = jt.sparse.spmm(mat, ones)
    output = output.divide(norm + 1e-12)
    return output

class OctreeInterp(nn.Module):
    r''' Interpolates the points with an octree feature. '''
    
    def __init__(self, method: str = 'linear', nempty: bool = False,
                 bound_check: bool = False, rescale_pts: bool = True):
        super().__init__()
        self.method = method
        self.nempty = nempty
        self.bound_check = bound_check
        self.rescale_pts = rescale_pts
        self.func = octree_linear_pts if method == 'linear' else octree_nearest_pts
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int,
                pts: jt.Var):
        # 将点从 [-1, 1] 缩放到 [0, 2^depth]
        if self.rescale_pts:
            scale = 2 ** (depth - 1)
            #pts = pts.clone()
            pts[:, :3] = (pts[:, :3] + 1.0) * scale
        
        return self.func(data, octree, depth, pts, self.nempty, self.bound_check)
    
    def extra_repr(self) -> str:
        return (f'method={self.method}, nempty={self.nempty}, '
                f'bound_check={self.bound_check}, rescale_pts={self.rescale_pts}')

def octree_nearest_upsample(data: jt.Var, octree: MyOctree, depth: int,
                            nempty: bool = False):
    r''' Upsamples the octree node features with nearest-neighbor interpolation. '''
    
    nnum = octree.nnum_nempty[depth] if nempty else octree.nnum[depth]
    assert data.shape[0] == nnum, f'Input data shape {data.shape[0]} != expected {nnum}'
    
    out = data
    if not nempty:
        out = octree.octree_depad(out, depth)
    
    # 每个父节点重复8次对应8个子节点
    out = jt.unsqueeze(out, 1).repeat(1, 8, 1)
    m = jt.flatten(out, 0, 1)  
    
    if nempty:
        # 仅保留非空节点的特征
        out = octree.octree_depad(out, depth+1)
    
    return out

class OctreeUpsample(nn.Module):
    r''' Upsamples octree node features to a higher depth. '''
    
    def __init__(self, method: str = 'linear', nempty: bool = False):
        super().__init__()
        self.method = method
        self.nempty = nempty
        self.func = octree_linear_pts if method == 'linear' else octree_nearest_pts
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int,
                target_depth: Optional[int] = None):
        if target_depth is None:
            target_depth = depth + 1
        if target_depth == depth:
            return data
        assert target_depth >= depth, 'target_depth must be greater than depth'
        
        # 对于最近邻上采样且目标深度为depth+1的特殊情况
        if target_depth == depth + 1 and self.method == 'nearest':
            return octree_nearest_upsample(data, octree, depth, self.nempty)
        
        # 获取目标深度的所有点坐标
        xyzb = octree.xyzb(target_depth, self.nempty)
        pts = jt.stack(xyzb, dim=1).int32()
        
        # 缩放点坐标到源深度空间
        scale_factor = 2 ** (depth - target_depth)
        pts[:, :3] = (pts[:, :3] + 0.5) * scale_factor
        
        return self.func(data, octree, depth, pts, self.nempty)
    
    def extra_repr(self) -> str:
        return f'method={self.method}, nempty={self.nempty}'