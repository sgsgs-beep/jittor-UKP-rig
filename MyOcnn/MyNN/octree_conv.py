# --------------------------------------------------------
# Octree-based Sparse Convolutional Neural Networks (Jittor Version)
# Converted from PyTorch implementation
# --------------------------------------------------------

import jittor as jt
from jittor import nn
from jittor import init
from jittor import Function
from typing import List

from MyOcnn.MyOctree.MyOctree import MyOctree
#from ocnn.utils import scatter_add, xavier_uniform_, resize_with_last_val, list2str
from .octree2col import octree2col, col2octree
#from .octree_pad import octree_pad, octree_depad
from MyOcnn.MyOctree.utils import scatter_add, xavier_uniform_, resize_with_last_val, list2str



class OctreeConvBase:

  def __init__(self, in_channels: int, out_channels: int,
               kernel_size: List[int] = [3], stride: int = 1,
               nempty: bool = False, max_buffer: int = int(2e8)):
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = resize_with_last_val(kernel_size)
    self.kernel = list2str(self.kernel_size)
    self.stride = stride
    self.nempty = nempty
    self.max_buffer = max_buffer

    self.kdim = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2]
    self.in_conv = in_channels if self.is_conv_layer() else out_channels
    self.out_conv = out_channels if self.is_conv_layer() else in_channels
    self.weights_shape = (self.kdim, self.in_conv, self.out_conv)

  def is_conv_layer(self):
    raise NotImplementedError

  def setup(self, octree: MyOctree, depth: int):
    self.in_depth = depth
    self.out_depth = depth
    self.neigh_depth = depth
    if self.stride == 2:
      if self.is_conv_layer():
        self.out_depth = depth - 1
      else:
        self.out_depth = depth + 1
        self.neigh_depth = depth + 1

    if self.nempty:
      self.in_h = octree.nnum_nempty[self.in_depth]
      self.out_h = octree.nnum_nempty[self.out_depth]
    else:
      self.in_h = octree.nnum[self.in_depth]
      self.out_h = octree.nnum[self.out_depth]
      if self.stride == 2:
        if self.is_conv_layer():
          self.out_h = octree.nnum_nempty[self.out_depth]
        else:
          self.in_h = octree.nnum_nempty[self.in_depth]
    self.in_shape = (self.in_h, self.in_channels)
    self.out_shape = (self.out_h, self.out_channels)

    self.neigh = octree.get_neigh(
        self.neigh_depth, self.kernel, self.stride, self.nempty)

    self.buffer_n = 1
    self.buffer_h = self.neigh.shape[0]
    ideal_size = self.buffer_h * self.kdim * self.in_conv
    if ideal_size > self.max_buffer:
      kc = self.kdim * self.in_conv
      max_buffer = self.max_buffer // kc * kc
      self.buffer_n = (ideal_size + max_buffer - 1) // max_buffer
      self.buffer_h = (self.buffer_h + self.buffer_n - 1) // self.buffer_n
    self.buffer_shape = (self.buffer_h, self.kdim, self.in_conv)

  def check_and_init(self, data: jt.Var):
    assert tuple(data.shape) == self.in_shape, 'Input shape mismatch'
    return jt.zeros((self.out_shape[0].item(),self.out_shape[1]), dtype=data.dtype)

  def forward_gemm(self, out: jt.Var, data: jt.Var, weights: jt.Var):
    if data.dtype != out.dtype:
      data = data.cast(out.dtype)
    if weights.dtype != out.dtype:
      weights = weights.cast(out.dtype)

    buffer = jt.empty(self.buffer_shape, dtype=data.dtype)

    for i in range(self.buffer_n):
      start = i * self.buffer_h
      end = (i+1)* self.buffer_h

      if end > self.neigh.shape[0]:
        dis = end - self.neigh.shape[0]
        end = self.neigh.shape[0]
        buffer, _ = jt.split(buffer, [self.buffer_h-dis, dis])
        #buffer, _ = buffer.split([self.buffer_h-dis, dis])

      neigh_i = self.neigh[start:end]
      valid = neigh_i >= 0
      #buffer.stop_grad()
      #init.constant_(buffer, 0)  
      init.fill(buffer, 0)  
      buffer[valid] = data[neigh_i[valid]]
      out[start:end] = jt.matmul(jt.flatten(buffer,1,2),jt.flatten(weights,0,1))

    return out

  def backward_gemm(self, out: jt.Var, grad: jt.Var, weights: jt.Var):
    if grad.dtype != out.dtype:
      grad = grad.cast(out.dtype)
    if weights.dtype != out.dtype:
      weights = weights.cast(out.dtype)

    for i in range(self.buffer_n):
      start = i * self.buffer_h
      end = (i + 1) * self.buffer_h 
      
      if end > self.neigh.shape[0]:
         end = self.neigh.shape[0]

      buffer = jt.matmul(grad[start:end], jt.flatten(weights,0,1).t())
      buffer = buffer.view(-1, self.buffer_shape[1], self.buffer_shape[2])
      buffer = buffer.cast(out.dtype)
      neigh_i = self.neigh[start:end]
      valid = neigh_i >= 0


      out = scatter_add(buffer[valid], neigh_i[valid], dim=0, out=out)

    return out

  def weight_gemm(self, out: jt.Var, data: jt.Var, grad: jt.Var):
    if data.dtype != out.dtype:
      data = data.cast(out.dtype)
    if grad.dtype != out.dtype:
      grad = grad.cast(out.dtype)

    out_shape = out.shape

    out = jt.flatten(out, 0, 1)

    buffer = jt.empty(self.buffer_shape)

    for i in range(self.buffer_n):
      start = i * self.buffer_h
      end = (i + 1) * self.buffer_h

      if end > self.neigh.shape[0]:
        d = end - self.neigh.shape[0]
        end = self.neigh.shape[0]
        buffer, _ = jt.split(buffer, [self.buffer_h - d, d])

      neigh_i = self.neigh[start:end]
      valid = neigh_i >= 0
      #buffer.stop_grad()
      #init.constant_(buffer, 0)  
      init.fill(buffer, 0)
      buffer[valid] = data[neigh_i[valid]]

      out += jt.matmul(jt.flatten(buffer,1,2).t(), grad[start:end])


    #return out.reshape(out_shape)
    return out.view(out_shape)
  
class _OctreeConv(OctreeConvBase):
  r''' Instantiates _OctreeConvBase by overriding `is_conv_layer`
  '''

  def is_conv_layer(self): return True


class _OctreeDeconv(OctreeConvBase):
  r''' Instantiates _OctreeConvBase by overriding `is_conv_layer`
  '''

  def is_conv_layer(self): return False

  
class OctreeConvFunction(Function):

    def execute(self, data: jt.Var, weights: jt.Var, octree, depth: int, in_channels: int, out_channels: int,
                kernel_size: List[int] = [3, 3, 3], stride: int = 1,
                nempty: bool = False, max_buffer: int = int(2e8)):
        # 初始化卷积操作
        octree_conv = _OctreeConv(
            in_channels, out_channels, kernel_size, stride, nempty, max_buffer)
        octree_conv.setup(octree, depth)
        out = octree_conv.check_and_init(data)
        out = octree_conv.forward_gemm(out, data, weights)

        # 保存反向传播所需内容
        self.save_vars = data, weights
        self.octree_conv = octree_conv
        return out
      
    def grad(self, grad):
        data, weights = self.save_vars
        octree_conv = self.octree_conv

        grad_data = None
        grad_weights = None
        

        # 仅计算前两个参数的梯度
        #if self.needs_input_grad[0]:  # 对应 data
        
        if data.requires_grad == False:
          grad_data = jt.zeros(data.shape, data.dtype)
          grad_data = octree_conv.backward_gemm(grad_data, grad, weights)
        
        #if self.needs_input_grad[1]:  # 对应 weights
        if weights.requires_grad == False:
          grad_weights = jt.zeros(weights.shape, weights.dtype)
          grad_weights = octree_conv.weight_gemm(grad_weights, data, grad)
        
        # 返回10个梯度值：前2个有值，后8个为None
        #return grad_data, grad_weights, *[None] * 8
        return (grad_data, grad_weights) + (None,) * 8
    
# OctreeDeconvFunction 转换
class OctreeDeconvFunction(Function):
    def execute(self, data: jt.Var, weights: jt.Var, octree, depth: int, in_channels: int, out_channels: int,
                kernel_size: List[int] = [3, 3, 3], stride: int = 1,
                nempty: bool = False, max_buffer: int = int(2e8)):
        octree_deconv = _OctreeDeconv(
            in_channels, out_channels, kernel_size, stride, nempty, max_buffer)
        octree_deconv.setup(octree, depth)
        out = octree_deconv.check_and_init(data)
        out = octree_deconv.backward_gemm(out, data, weights)
        self.save_vars = data, weights
        self.octree_deconv = octree_deconv
        return out

    def grad(self, grad):
        data, weights = self.save_vars
        octree_deconv = self.octree_deconv
        grad_data, grad_weights = None, None
        
        #if self.needs_input_grad[0]:
        if data.requires_grad == False:
          grad_data = jt.zeros(data.shape, data.dtype)
          grad_data = octree_deconv.forward_gemm(grad_data, grad, weights)
        
        #if self.needs_input_grad[1]:
        if weights.requires_grad == False:
          grad_weights = jt.zeros(weights.shape, weights.dtype)
          grad_weights = octree_deconv.weight_gemm(grad_weights, grad, data)
        
        #return grad_data, grad_weights, *[None] * 8
        return (grad_data, grad_weights) + (None,) * 8

# 别名定义
octree_conv = OctreeConvFunction.apply
octree_deconv = OctreeDeconvFunction.apply



class OctreeConv(OctreeConvBase, nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False, direct_method: bool = False,
                 use_bias: bool = False, max_buffer: int = int(2e8)):
        super().__init__(
            in_channels, out_channels, kernel_size, stride, nempty, max_buffer)
        
        self.direct_method = direct_method
        self.use_bias = use_bias
        
        # 初始化权重参数
        self.weights = jt.init.uniform(self.weights_shape)
        self.weights = init.xavier_uniform_(self.weights)
        self.weights.requires_grad = True

        if self.use_bias:
            #self.bias = jt.init.uniform((out_channels))
            self.bias = jt.nn.init.zero_(self.bias)
            self.bias.requires_grad = True
        #self.reset_parameters()
    
    def reset_parameters(self):
      # Xavier 均匀初始化权重
      init.xavier_uniform_(self.weights)
      if self.use_bias:
          # 零初始化偏置
          jt.nn.init.zero_(self.bias)
    
    def is_conv_layer(self):
        return True
    
    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        if self.direct_method:
            # 直接方法：使用 octree2col 和矩阵乘法
            col = octree2col(
                data, octree, depth, self.kernel, self.stride, self.nempty)
            # 展平权重矩阵并进行矩阵乘法
            col_flatten = jt.flatten(col,start_dim= 1)
            weights_flatten = jt.flatten(self.weights, 0, 1)
            out = jt.matmul(col_flatten, weights_flatten)
        else:

            # 间接方法：使用自定义卷积函数
            out = octree_conv(
              data, self.weights, octree, depth, self.in_channels,
              self.out_channels, self.kernel_size, self.stride, self.nempty,
              self.max_buffer)
    
    # 添加偏置
        if self.use_bias:
            out += self.bias
        
        # 如果步长为2且包含空节点，进行填充
        if self.stride == 2 and not self.nempty:
            out = octree.octree_pad(out, depth-1)
        
        return out
    
    def extra_repr(self) -> str:
        return ('in_channels={}, out_channels={}, kernel_size={}, stride={}, '
                'nempty={}, bias={}').format(
                    self.in_channels, self.out_channels,
                    self.kernel_size, self.stride, self.nempty, self.use_bias)
                
class OctreeDeconv(OctreeConv):
    def is_conv_layer(self):
        return False

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        depth_col = depth
        if self.stride == 2:
            depth_col = depth + 1
            if not self.nempty:
                data = octree.octree_depad(data, depth)

        if self.direct_method:
            # 权重矩阵处理: [out_c, in_c, *kernel] -> [in_c * prod(kernel), out_c]
            #weights_flat = self.weights.view(self.weights.shape[0], -1).t()
            weights_flat = jt.flatten(self.weights, 0, 1)
            weights_flat = weights_flat.t()
            col = jt.matmul(data, weights_flat)
            
            # 重塑为列格式: [N, kdim, in_c]
            col = col.view(col.shape[0], self.kdim, -1)
            
            # 将列数据转换回八叉树格式
            out = col2octree(
                col, octree, depth_col, self.kernel, self.stride, self.nempty)
        else:
            # 使用自定义反卷积函数
            out = octree_deconv(
                data, self.weights, octree, depth, self.in_channels,
                self.out_channels, self.kernel_size, self.stride, self.nempty,
                self.max_buffer)

        if self.use_bias:
          out += self.bias
        return out
       
