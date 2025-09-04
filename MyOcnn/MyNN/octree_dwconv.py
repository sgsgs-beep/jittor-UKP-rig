import jittor as jt
from jittor import nn, init
from typing import List

from ocnn.octree import Octree
from ocnn.utils import scatter_add, xavier_uniform_
from .octree_pad import octree_pad
from .octree_conv import OctreeConvBase

class OctreeDWConvBase(OctreeConvBase):
    def __init__(self, in_channels: int, kernel_size: List[int] = [3],
                 stride: int = 1, nempty: bool = False,
                 max_buffer: int = int(2e8)):
        super().__init__(
            in_channels, in_channels, kernel_size, stride, nempty, max_buffer)
        self.weights_shape = (self.kdim, 1, in_channels)  # 深度可分离卷积权重形状

    def is_conv_layer(self): 
        return True

    def forward_gemm(self, out: jt.Var, data: jt.Var, weights: jt.Var):
        # 类型检查
        if data.dtype != out.dtype:
            data = data.to(out.dtype)
        if weights.dtype != out.dtype:
            weights = weights.to(out.dtype)

        # 初始化缓冲区
        buffer = jt.zeros(self.buffer_shape, dtype=out.dtype)

        # 循环处理每个子矩阵
        weights_flat = weights.reshape(-1, self.out_channels)
        for i in range(self.buffer_n):
            start = i * self.buffer_h
            end = min((i + 1) * self.buffer_h, self.neigh.shape[0])
            
            # 获取当前块
            neigh_i = self.neigh[start:end]
            valid = neigh_i >= 0
            
            # 重置缓冲区并填充有效数据
            buffer.assign(0)
            buffer_index = jt.arange(0, end-start)
            buffer = buffer.index_assign(buffer_index[valid], data[neigh_i[valid]])
            
            # 使用einsum进行矩阵乘法
            out[start:end] = jt.einsum('ikc,kc->ic', buffer, weights_flat)
        
        return out

    def backward_gemm(self, out: jt.Var, grad: jt.Var, weights: jt.Var):
        # 类型检查
        if grad.dtype != out.dtype:
            grad = grad.to(out.dtype)
        if weights.dtype != out.dtype:
            weights = weights.to(out.dtype)

        # 循环处理每个子矩阵
        weights_flat = weights.reshape(-1, self.out_channels)
        for i in range(self.buffer_n):
            start = i * self.buffer_h
            end = min((i + 1) * self.buffer_h, self.neigh.shape[0])
            
            # 使用einsum计算梯度
            buffer = jt.einsum('ic,kc->ikc', grad[start:end], weights_flat)
            
            # 执行col2octree
            neigh_i = self.neigh[start:end]
            valid = neigh_i >= 0
            out = scatter_add(buffer[valid], neigh_i[valid], dim=0, out=out)
        
        return out

    def weight_gemm(self, out: jt.Var, data: jt.Var, grad: jt.Var):
        # 类型检查
        if data.dtype != out.dtype:
            data = data.to(out.dtype)
        if grad.dtype != out.dtype:
            grad = grad.to(out.dtype)

        # 记录输出形状
        out_shape = out.shape
        out = out.reshape(-1, self.out_channels)
        
        # 初始化缓冲区
        buffer = jt.zeros(self.buffer_shape, dtype=out.dtype)
        
        # 循环处理每个子矩阵
        for i in range(self.buffer_n):
            start = i * self.buffer_h
            end = min((i + 1) * self.buffer_h, self.neigh.shape[0])
            
            # 重置缓冲区并填充有效数据
            buffer.assign(0)
            neigh_i = self.neigh[start:end]
            valid = neigh_i >= 0
            buffer_index = jt.arange(0, end-start)
            buffer = buffer.index_assign(buffer_index[valid], data[neigh_i[valid]])
            
            # 使用einsum累积梯度
            out += jt.einsum('ikc,ic->kc', buffer, grad[start:end])
        
        return out.reshape(out_shape)


class OctreeDWConvFunction(nn.Module):
    def execute(self, data: jt.Var, weights: jt.Var, octree: Octree,
                depth: int, in_channels: int, kernel_size: List[int] = [3, 3, 3],
                stride: int = 1, nempty: bool = False, max_buffer: int = int(2e8)):
        octree_conv = OctreeDWConvBase(
            in_channels, kernel_size, stride, nempty, max_buffer)
        octree_conv.setup(octree, depth)
        out = octree_conv.check_and_init(data)
        out = octree_conv.forward_gemm(out, data, weights)
        
        self.save_vars = data, weights
        self.octree_conv = octree_conv
        return out

    def grad(self, grad_output):
        data, weights = self.save_vars
        octree_conv = self.octree_conv
        
        grad_data = None
        if self.needs_input_grad[0]:
            grad_data = jt.zeros_like(data)
            grad_data = octree_conv.backward_gemm(grad_data, grad_output, weights)
        
        grad_weights = None
        if self.needs_input_grad[1]:
            grad_weights = jt.zeros_like(weights)
            grad_weights = octree_conv.weight_gemm(grad_weights, data, grad_output)
        
        return grad_data, grad_weights, *[None] * 7

# 别名
octree_dwconv = OctreeDWConvFunction.apply


class OctreeDWConv(OctreeDWConvBase, nn.Module):
    def __init__(self, in_channels: int, kernel_size: List[int] = [3],
                 stride: int = 1, nempty: bool = False, use_bias: bool = False,
                 max_buffer: int = int(2e8)):
        super().__init__(in_channels, kernel_size, stride, nempty, max_buffer)
        
        self.use_bias = use_bias
        self.weights = jt.zeros(self.weights_shape)
        if self.use_bias:
            self.bias = jt.zeros(in_channels)
        self.reset_parameters()

    def reset_parameters(self):
        xavier_uniform_(self.weights)
        if self.use_bias:
            init.constant_(self.bias, 0)

    def execute(self, data: jt.Var, octree: Octree, depth: int):
        out = octree_dwconv(
            data, self.weights, octree, depth, self.in_channels,
            self.kernel_size, self.stride, self.nempty, self.max_buffer)
        
        if self.use_bias:
            out += self.bias
        
        if self.stride == 2 and not self.nempty:
            out = octree_pad(out, octree, depth-1)
        
        return out

    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'nempty={self.nempty}, bias={self.use_bias}')