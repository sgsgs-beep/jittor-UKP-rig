from typing import Union, List

import jittor as jt
from .points import Points
from .shuffled_key import xyz2key, key2xyz
from .utils import range_grid, scatter_add ,trunc_div, cumsum
#from MyOcnn.nn.octree_pad import octree_pad


class MyOctree:
  r''' Builds an octree from an input point cloud.

  Args:
    depth (int): The octree depth.
    full_depth (int): The octree layers with a depth small than
        :attr:`full_depth` are forced to be full.
    batch_size (int): The octree batch size.
    device (torch.device or str): Choose from :obj:`cpu` and :obj:`gpu`.
        (default: :obj:`cpu`)

  .. note::
    The octree data structure requires that if an octree node has children nodes,
    the number of children nodes is exactly 8, in which some of the nodes are
    empty and some nodes are non-empty. The properties of an octree, including
    :obj:`keys`, :obj:`children` and :obj:`neighs`, contain both non-empty and
    empty nodes, and other properties, including :obj:`features`, :obj:`normals`
    and :obj:`points`, contain only non-empty nodes.

  .. note::
    The point cloud must be strictly in range :obj:`[-1, 1]`. A good practice
    is to normalize it into :obj:`[-0.99, 0.99]` or :obj:`[0.9, 0.9]` to retain
    some margin.
  '''

  def __init__(self, depth: int, full_depth: int = 2, batch_size: int = 1,
                **kwargs):
    super().__init__()
    self.depth = depth
    self.full_depth = full_depth
    self.batch_size = batch_size
    #self.device = device

    self.reset()

  def reset(self):
    r''' Resets the Octree status and constructs several lookup tables.
    '''

    # octree features in each octree layers
    num = self.depth + 1
    self.keys = [None] * num
    self.children = [None] * num
    self.neighs = [None] * num
    self.features = [None] * num
    self.normals = [None] * num
    self.points = [None] * num

    # octree node numbers in each octree layers.
    # TODO: decide whether to settle them to 'gpu' or not?
    self.nnum = jt.zeros(num, dtype=jt.int32)
    self.nnum_nempty = jt.zeros(num, dtype=jt.int32)

    # the following properties are valid after `merge_octrees`.
    # TODO: make them valid after `octree_grow`, `octree_split` and `build_octree`
    batch_size = self.batch_size
    self.batch_nnum = jt.zeros(num, batch_size, dtype=jt.int32)
    self.batch_nnum_nempty = jt.zeros(num, batch_size, dtype=jt.int32)

    # construct the look up tables for neighborhood searching
    center_grid = range_grid(2, 3)    # (8, 3)
    displacement = range_grid(-1, 1)  # (27, 3)
    neigh_grid= jt.unsqueeze(center_grid, 1) + displacement  # (8, 27, 3)
    #parent_grid = trunc_div(neigh_grid, 2)
    parent_grid = neigh_grid // 2
    child_grid = neigh_grid % 2
    self.lut_parent = jt.sum(
        parent_grid * jt.array([9, 3, 1]), dim=2)
    self.lut_child = jt.sum(
        child_grid * jt.array([4, 2, 1]), dim=2)

    # lookup tables for different kernel sizes
    self.lut_kernel = {
        '222': jt.array([13, 14, 16, 17, 22, 23, 25, 26]),
        '311': jt.array([4, 13, 22]),
        '131': jt.array([10, 13, 16]),
        '113': jt.array([12, 13, 14]),
        '331': jt.array([1, 4, 7, 10, 13, 16, 19, 22, 25]),
        '313': jt.array([3, 4, 5, 12, 13, 14, 21, 22, 23]),
        '133': jt.array([9, 10, 11, 12, 13, 14, 15, 16, 17]),
    }

  def octree_grow_full(self, depth: int, update_neigh: bool = True):
    r''' Builds the full octree, which is essentially a dense volumetric grid.

    Args:
      depth (int): The depth of the octree.
      update_neigh (bool): If True, construct the neighborhood indices.
    '''

    # check
    assert depth <= self.full_depth, 'error'

    # node number
    num = 1 << (3 * depth)
    self.nnum[depth] = num * self.batch_size
    self.nnum_nempty[depth] = num * self.batch_size

    # update key
    key = jt.arange(num, dtype=jt.int32)
    bs = jt.arange(self.batch_size, dtype=jt.int32 )
    #key = jt.unsqueeze(key,0) | (jt.unsqueeze(bs,1) << 48)
    key = jt.unsqueeze(key, 0) | (jt.unsqueeze(bs, 1) << 24)
    self.keys[depth] = key.view(-1)

    # update children
    self.children[depth] = jt.arange(
        num * self.batch_size, dtype=jt.int32)

    # update neigh if needed
    if update_neigh:
      self.construct_neigh(depth)

  def construct_neigh(self, depth: int):
    r''' Constructs the :obj:`3x3x3` neighbors for each octree node.

    Args:
      depth (int): The octree depth with a value larger than 0 (:obj:`>0`).
    '''

    if depth <= self.full_depth:
      nnum = 1 << (3 * depth)
      key = jt.arange(nnum, dtype=jt.int32)
      x, y, z, _ = key2xyz(key, depth)
      xyz = jt.stack([x, y, z], dim=-1)  # (N,  3)
      grid = range_grid(-1, 1)   # (27, 3)
      xyz = jt.unsqueeze(xyz,1) + grid         # (N, 27, 3)
      xyz = xyz.view(-1, 3)                 # (N*27, 3)
      neigh = xyz2key(xyz[:, 0], xyz[:, 1], xyz[:, 2], depth=depth)

      bs = jt.arange(self.batch_size, dtype=jt.int32)
      neigh = neigh + jt.unsqueeze(bs,1) * nnum  # (N*27,) + (B, 1) -> (B, N*27)

      bound = 1 << depth
      invalid = jt.logical_or(jt.any((xyz < 0),1), jt.any((xyz >= bound),1))
      neigh[:, invalid] = -1
      self.neighs[depth] = neigh.view(-1, 27)  # (B*N, 27)

    else:
      child_p = self.children[depth-1]
      nempty = child_p >= 0
      neigh_p = self.neighs[depth-1][nempty]   # (N, 27)
      neigh_p = neigh_p[:, self.lut_parent]    # (N, 8, 27)
      child_p = child_p[neigh_p]               # (N, 8, 27)
      invalid = jt.logical_or(child_p < 0, neigh_p < 0)   # (N, 8, 27)
      neigh = child_p * 8 + self.lut_child
      neigh[invalid] = -1
      self.neighs[depth] = neigh.view(-1, 27)


  def build_octree(self, point_cloud: Points):
    r''' Builds an octree from a point cloud.

    Args:
      point_cloud (Points): The input point cloud.

    .. note::
      The point cloud must be strictly in range :obj:`[-1, 1]`. A good practice
      is to normalize it into :obj:`[-0.99, 0.99]` or :obj:`[0.9, 0.9]` to retain
      some margin.
    '''

    #self.device = point_cloud.device
    assert point_cloud.batch_size == self.batch_size, 'Inconsistent batch_size'

    # normalize points from [-1, 1] to [0, 2^depth]. #[L:Scale]
    scale = 2 ** (self.depth - 1)
    points = (point_cloud.points + 1.0) * scale
    # get the shuffled key and sort
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    b = None if self.batch_size == 1 else point_cloud.batch_id.view(-1)
    key = xyz2key(x, y, z, b, self.depth)
    #asdf = jt.misc.unique(input = jt.array([1, 3, 2, 3]), return_inverse=False,return_counts=False, dim =None)
    node_key, idx, counts = jt.unique(
        key, return_inverse=True, return_counts=True)

    # layer 0 to full_layer: the octree is full in these layers
    for d in range(self.full_depth+1):
      self.octree_grow_full(d, update_neigh=False)

    # layer depth_ to full_layer_
    for d in range(self.depth, self.full_depth, -1):
      # compute parent key, i.e. keys of layer (d -1)
      pkey = node_key >> 3
      pkey, pidx, _ = unique_consecutive(
          pkey, return_inverse=True, return_counts=True)

      # augmented key
      key = (jt.unsqueeze(pkey, -1) << 3) + jt.arange(8)
      self.keys[d] = jt.view(key,-1)
      self.nnum[d] = key.numel()
      self.nnum_nempty[d] = node_key.numel()

      # children
      addr = (pidx << 3) | (node_key % 8)
      children = -jt.ones(
          self.nnum[d].item(), dtype=jt.int32)
      children[addr] = jt.arange(
          self.nnum_nempty[d], dtype=jt.int32)
      self.children[d] = children

      # cache pkey for the next iteration
      # Use `pkey >> 45` instead of `pkey >> 48` in L199 since pkey is already
      # shifted to the right by 3 bits in L177
      node_key = pkey if self.batch_size == 1 else  ((pkey >> 24) << 27) | (pkey & ((1 << 24) - 1))
          #((pkey >> 45) << 48) | (pkey & ((1 << 45) - 1))

    # set the children for the layer full_layer,
    # now the node_keys are the key for full_layer
    d = self.full_depth
    children = -jt.ones_like(self.children[d])
    nempty_idx = node_key if self.batch_size == 1 else  ((node_key >> 24) << (3 * d)) | (node_key & ((1 << 24) - 1))
        #((node_key >> 48) << (3 * d)) | (node_key & ((1 << 48) - 1))
    children[nempty_idx] = jt.arange(
        node_key.numel(), dtype=jt.int32)
    self.children[d] = children
    self.nnum_nempty[d] = node_key.numel()

    # average the signal for the last octree layer
    d = self.depth
    points = scatter_add(points, idx, dim=0)  # points is rescaled in [L:Scale]
    self.points[d] = points / jt.unsqueeze(counts,1)
    if point_cloud.normals is not None:
      normals = scatter_add(point_cloud.normals, idx, dim=0)
      
      self.normals[d] = normals / jt.norm(normals, dim=1, keepdims=True)
    if point_cloud.features is not None:
      features = scatter_add(point_cloud.features, idx, dim=0)
      self.features[d] = features / jt.unsqueeze(counts,1)

    return idx
  
  def construct_all_neigh(self):
    for depth in range(1, self.depth+1):
      self.construct_neigh(depth)

  def merge_octrees(octrees: List['MyOctree']):

    # init and check
    octree = MyOctree(depth=octrees[0].depth, full_depth=octrees[0].full_depth,
                    batch_size=len(octrees))
    for i in range(1, octree.batch_size):
      condition = (octrees[i].depth == octree.depth and
                  octrees[i].full_depth == octree.full_depth)
      assert condition, 'The check of merge_octrees failed'

    # node num
    batch_nnum = jt.stack(
        [octrees[i].nnum for i in range(octree.batch_size)], dim=1)
    batch_nnum_nempty = jt.stack(
        [octrees[i].nnum_nempty for i in range(octree.batch_size)], dim=1)
    octree.nnum = jt.sum(batch_nnum, dim=1)
    octree.nnum_nempty = jt.sum(batch_nnum_nempty, dim=1)
    octree.batch_nnum = batch_nnum
    octree.batch_nnum_nempty = batch_nnum_nempty
    nnum_cum = cumsum(batch_nnum_nempty, dim=1, exclusive=True)

    # merge octre properties
    for d in range(octree.depth+1):
      # key
      keys = [None] * octree.batch_size
      for i in range(octree.batch_size):
        #key = octrees[i].keys[d] & ((1 << 48) - 1)  # clear the highest bits
        #keys[i] = key | (i << 48)
        key = octrees[i].keys[d] & ((1 << 24) - 1)  # clear the highest bits
        keys[i] = key | (i << 24)
      octree.keys[d] = jt.concat(keys, dim=0)

      # children
      children = [None] * octree.batch_size
      for i in range(octree.batch_size):
        child = octrees[i].children[d].clone()  # !! `clone` is used here to avoid
        mask = child >= 0                       # !! modifying the original octrees
        child[mask] = child[mask] + nnum_cum[d, i]
        children[i] = child
      octree.children[d] = jt.concat(children, dim=0)

      # features
      if octrees[0].features[d] is not None and d == octree.depth:
        features = [octrees[i].features[d] for i in range(octree.batch_size)]
        octree.features[d] = jt.concat(features, dim=0)

      # normals
      if octrees[0].normals[d] is not None and d == octree.depth:
        normals = [octrees[i].normals[d] for i in range(octree.batch_size)]
        octree.normals[d] = jt.concat(normals, dim=0)

      # points
      if octrees[0].points[d] is not None and d == octree.depth:
        points = [octrees[i].points[d] for i in range(octree.batch_size)]
        octree.points[d] = jt.concat(points, dim=0)

    return octree
  
  def merge_points(points: List['Points'], update_batch_info: bool = True):
    out = Points(jt.zeros(1, 3))
    out.points = jt.concat([p.points for p in points], dim=0)
    if points[0].normals is not None:
      out.normals = jt.concat([p.normals for p in points], dim=0)
    if points[0].features is not None:
      out.features = jt.concat([p.features for p in points], dim=0)
    if points[0].labels is not None:
      out.labels = jt.concat([p.labels for p in points], dim=0)

    if update_batch_info:
      out.batch_size = len(points)
      out.batch_npt = jt.Var([p.npt for p in points]).int32
      out.batch_id = jt.concat([p.points.new_full((p.npt, 1), i)
                                for i, p in enumerate(points)], dim=0)
    return out
  
  def get_input_feature(self, feature: str, nempty: bool = False):
    features = list()
    depth = self.depth
    feature = feature.upper()
    if 'N' in feature:
      features.append(self.normals[depth])

    if 'L' in feature or 'D' in feature:
      local_points = self.points[depth] % 1 - 0.5

    if 'D' in feature:
      dis = jt.sum(local_points * self.normals[depth], dim=1, keepdims=True)
      features.append(dis)

    if 'L' in feature:
      features.append(local_points)

    if 'P' in feature:
      scale = 2 ** (1 - depth)   # normalize [0, 2^depth] -> [-1, 1]
      global_points = self.points[depth] * scale - 1.0
      features.append(global_points)

    if 'F' in feature:
      features.append(self.features[depth])

    out = jt.concat(features, dim=1)
    if not nempty:
      out = self.octree_pad(out, depth)
    return out
  
  def nempty_mask(self, depth: int):
   
    return self.children[depth] >= 0
  
  def octree_pad(self, data: jt.Var, depth: int, val: float = 0.0):

    mask = self.nempty_mask(depth)
    size = (self.nnum[depth].item(), data.shape[1])  # (N, C)
    out = jt.full(size, val, dtype=data.dtype)
    out[mask] = data
    return out
  
  def octree_depad(self, data: jt.Var, depth: int):
    mask = self.nempty_mask(depth)
    return data[mask]
    
  def get_neigh(self, depth: int, kernel: str = '333', stride: int = 1,
                nempty: bool = False):
    r''' Returns the neighborhoods given the depth and a kernel shape.

    Args:
      depth (int): The octree depth with a value larger than 0 (:obj:`>0`).
      kernel (str): The kernel shape from :obj:`333`, :obj:`311`, :obj:`131`,
          :obj:`113`, :obj:`222`, :obj:`331`, :obj:`133`, and :obj:`313`.
      stride (int): The stride of neighborhoods (:obj:`1` or :obj:`2`). If the
          stride is :obj:`2`, always returns the neighborhood of the first
          siblings.
      nempty (bool): If True, only returns the neighborhoods of the non-empty
          octree nodes.
    '''

    if stride == 1:
      neigh = self.neighs[depth]
    elif stride == 2:
      # clone neigh to avoid self.neigh[depth] being modified
      neigh = self.neighs[depth][::8].clone()
    else:
      raise ValueError('Unsupported stride {}'.format(stride))

    if nempty:
      child = self.children[depth]
      if stride == 1:
        nempty_node = child >= 0
        neigh = neigh[nempty_node]
      valid = neigh >= 0
      neigh[valid] = child[neigh[valid]]#.astype(jt.int32)  # remap the index
      
    if kernel == '333':
      return neigh
    elif kernel in self.lut_kernel:
      lut = self.lut_kernel[kernel]
      return neigh[:, lut]
    else:
      raise ValueError('Unsupported kernel {}'.format(kernel))
  
  def xyzb(self, depth: int, nempty: bool = False):

    key = self.key(depth, nempty)
    return key2xyz(key, depth)
    
  def search_xyzb(self, query: jt.Var, depth: int, nempty: bool = False):
   

    key = xyz2key(query[:, 0], query[:, 1], query[:, 2], query[:, 3], depth)
    idx = self.search_key(key, depth, nempty)
    return idx
  
  def search_key(self, query: jt.Var, depth: int, nempty: bool = False):

    key = self.key(depth, nempty)
    idx = jt.searchsorted(key, query)

    valid = idx < key.shape[0]      # valid if in-bound
    found = key[idx[valid]] == query[valid]
    valid[valid.clone()] = found    # valid if found
    idx[valid.logical_not()] = -1   # set to -1 if invalid
    return idx

  def key(self, depth: int, nempty: bool = False):
    key = self.keys[depth]
    if nempty:
      mask = self.nempty_mask(depth)
      key = key[mask]
    return key
  

def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    """
    Jittor implementation of torch.unique_consecutive
    
    Args:
        input: input tensor
        return_inverse: whether to also return the indices for where elements in the original input
                       ended up in the returned unique list
        return_counts: whether to also return the counts for each unique element
        dim: the dimension to apply unique. If None, the unique of the flattened input is returned.
    
    Returns:
        unique tensor, and optionally inverse indices and counts
    """
    if dim is None:
        input = input.flatten()
        dim = 0
    
    # 沿着指定维度比较相邻元素是否相同
    if input.shape[dim] == 0:
        # 处理空tensor的情况
        if return_inverse and return_counts:
            return input, jt.zeros_like(input), jt.zeros_like(input)
        elif return_inverse or return_counts:
            return input, jt.zeros_like(input)
        else:
            return input
    
    # 计算相邻元素是否不同
    slices = [slice(None)] * len(input.shape)
    slices[dim] = slice(1, None)
    slices_prev = [slice(None)] * len(input.shape)
    slices_prev[dim] = slice(None, -1)
    
    # 比较当前元素与前一个元素是否不同
    is_diff = input[tuple(slices)] != input[tuple(slices_prev)]
    
    # 第一个元素总是被视为新的unique元素
    is_diff = jt.concat([jt.ones((1,), dtype=jt.bool).expand(is_diff.shape[:dim] + (1,) + is_diff.shape[dim+1:]), 
                               is_diff], dim=dim)
    
    # 获取unique元素的索引
    unique_idx = jt.where(is_diff)[0]
    
    # 提取unique元素
    unique = input.index_select(dim, unique_idx)
    
    # 处理返回值
    ret = (unique,)
    
    if return_inverse:
        # 计算inverse indices
        inv_idx = jt.cumsum(is_diff.int(), dim=dim) - 1
        ret += (inv_idx,)
    
    if return_counts:
        # 计算每个unique元素的连续出现次数
        if return_inverse:
            # 如果已经计算了is_diff，可以复用
            counts = jt.zeros_like(unique, dtype=jt.int32)
            counts.index_add_(dim, inv_idx, jt.ones_like(input))
        else:
            # 需要重新计算
            counts_idx = jt.where(is_diff)[0]
            next_idx = jt.concat([counts_idx[1:], jt.array([input.shape[dim]], dtype=counts_idx.dtype)])
            counts = next_idx - counts_idx
            counts = counts.reshape(unique.shape)
        ret += (counts,)
    
    return ret[0] if len(ret) == 1 else ret

# def numel(tensor: jt.Var) -> int:
#     total = 1
#     for dim in tensor.shape:
#         total *= dim
#     return total