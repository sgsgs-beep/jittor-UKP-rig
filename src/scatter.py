from jittor import jt
from typing import Optional
from MyOcnn.MyOctree.utils import broadcast, scatter_add_


def scatter_sum(src: jt.Var, index: jt.Var, dim: int = -1,
                out: Optional[jt.Var] = None,
                dim_size: Optional[int] = None) -> jt.Var:
    index = broadcast(index, src, dim)
    if out is None:
        size = list(jt.size(src))
        length = len(size)
        if dim_size is not None:
            size[dim] = dim_size
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = index.max().astype(jt.int32) + 1

        if length == 1:
            out = jt.zeros(size, dtype=src.dtype)
        else:
            out = jt.zeros((size[0].item(),size[1]), dtype=src.dtype)       
        return scatter_add_(out, dim, index, src)
    else:
        return scatter_add_(out, dim, index, src)

def scatter_mean(src: jt.Var, index: jt.Var, dim: int = -1,
                 out: Optional[jt.Var] = None,
                 dim_size: Optional[int] = None) -> jt.Var:
    out = scatter_sum(src, index, dim, out, dim_size)
    dim_size = jt.size(out,dim)
    
    index_dim = dim
    if index_dim < 0:
        index_dim = index_dim + src.dim()
    if index.dim() <= index_dim:
        index_dim = index.dim() - 1

    ones = jt.ones(jt.size(index), dtype=src.dtype)
    count = scatter_sum(ones, index, index_dim, None, dim_size)
    count[count < 1] = 1
    count = broadcast(count, out, dim)

    if out.dtype == jt.float32 or out.dtype == jt.float64:
        out = out / count
    else:
        out = out // count
    return out
