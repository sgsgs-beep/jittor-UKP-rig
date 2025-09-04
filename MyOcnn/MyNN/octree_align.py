import jittor as jt
from ocnn.octree import Octree  # 假设 Octree 类已适配 Jittor

def search_value(value: jt.Var, key: jt.Var, query: jt.Var):
    r''' Searches values according to sorted shuffled keys.

    Args:
        value (jt.Var): The input tensor with shape (N, C).
        key (jt.Var): The key tensor corresponds to :attr:`value` with shape 
            (N,), which contains sorted shuffled keys of an octree.
        query (jt.Var): The query tensor, which also contains shuffled keys.
    '''

    # 处理超出范围的查询
    out_of_bound = query > key[-1]

    # 搜索
    idx = jt.searchsorted(key, query)
    idx = idx.where(~out_of_bound, -1)  # 将超出范围的索引设为 -1
    found = key[idx] == query

    # 为输出分配找到的值
    out = jt.zeros((query.shape[0], value.shape[1]), dtype=value.dtype)
    out = out.assign(value[idx], where=found)
    return out

def octree_align(value: jt.Var, octree: Octree, octree_query: Octree,
                 depth: int, nempty: bool = False):
    r''' Wraps :func:`octree_align` to take octrees as input for convenience.
    '''

    key = octree.key(depth, nempty)
    query = octree_query.key(depth, nempty)
    assert key.shape[0] == value.shape[0], \
        f"Key shape {key.shape} != value shape {value.shape}"
    return search_value(value, key, query)