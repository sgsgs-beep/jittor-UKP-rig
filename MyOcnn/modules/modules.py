# modules.py

import jittor as jt
from jittor import nn
from typing import List
#from ocnn.nn import OctreeConv, OctreeDeconv, OctreeGroupNorm
#from ocnn.octree import Octree
#from MyOcnn.MyNN import OctreeConv, OctreeDeconv
from MyOcnn.MyNN.octree_conv import OctreeConv, OctreeDeconv
from MyOcnn.MyNN.octree_norm import OctreeGroupNorm

from MyOcnn.MyOctree.MyOctree import MyOctree



'''
checkpoint

def ckpt_conv_wrapper(conv_op, data, octree):
    dummy = jt.ones(1, dtype=jt.float32, requires_grad=True)

    def conv_wrapper(data, octree, dummy_tensor):
        return conv_op(data, octree)
    return conv_wrapper(data, octree, dummy)
'''

class OctreeConvBn(nn.Module):
    r''' A sequence of :class:`OctreeConv` and :obj:`BatchNorm`.

    Please refer to :class:`ocnn.nn.OctreeConv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.conv = OctreeConv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.bn = nn.BatchNorm1d(out_channels)

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data, octree, depth)
        out = self.bn(out)
        return out


class OctreeConvBnRelu(nn.Module):
    r''' A sequence of :class:`OctreeConv`, :obj:`BatchNorm`, and :obj:`Relu`.

    Please refer to :class:`ocnn.nn.OctreeConv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.conv = OctreeConv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.bn = nn.BatchNorm1d(out_channels)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data, octree, depth)
        out = self.bn(out)
        out = self.relu(out)
        return out


class OctreeDeconvBnRelu(nn.Module):
    r''' A sequence of :class:`OctreeDeconv`, :obj:`BatchNorm`, and :obj:`Relu`.

    Please refer to :class:`ocnn.nn.OctreeDeconv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.deconv = OctreeDeconv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.bn = nn.BatchNorm1d(out_channels)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.deconv(data, octree, depth)
        out = self.bn(out)
        out = self.relu(out)
        return out


class Conv1x1(nn.Module):
    r''' Performs a convolution with kernel :obj:`(1,1,1)`.

    The shape of octree features is :obj:`(N, C)`, where :obj:`N` is the node
    number and :obj:`C` is the feature channel. Therefore, :class:`Conv1x1` can be
    implemented with :class:`torch.nn.Linear`.
    '''

    def __init__(self, in_channels: int, out_channels: int, use_bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, use_bias)

    def execute(self, data: jt.Var):
        return self.linear(data)


class Conv1x1Bn(nn.Module):
    r''' A sequence of :class:`Conv1x1` and :class:`BatchNorm`.
    '''

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = Conv1x1(in_channels, out_channels, use_bias=False)
        self.bn = nn.BatchNorm1d(out_channels)

    def execute(self, data: jt.Var):
        out = self.conv(data)
        out = self.bn(out)
        return out


class Conv1x1BnRelu(nn.Module):
    r''' A sequence of :class:`Conv1x1`, :class:`BatchNorm` and :class:`Relu`.
    '''

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = Conv1x1(in_channels, out_channels, use_bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var):
        out = self.conv(data)
        out = self.bn(out)
        out = self.relu(out)
        return out
    
class FcBnRelu(nn.Module):
    r''' A sequence of :class:`FC`, :class:`BatchNorm` and :class:`Relu`.
    '''

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.fc = nn.Linear(in_channels, out_channels, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var):
        out = self.flatten(data)
        out = self.fc(out)
        out = self.bn(out)
        out = self.relu(out)
        return out


class OctreeConvGn(nn.Module):
    r''' A sequence of :class:`OctreeConv` and :obj:`OctreeGroupNorm`.

    Please refer to :class:`ocnn.nn.OctreeConv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int, group: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.conv = OctreeConv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.gn = OctreeGroupNorm(out_channels, group=group, nempty=nempty)

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data, octree, depth)
        out = self.gn(out, octree, depth)
        return out


class OctreeConvGnRelu(nn.Module):
    r''' A sequence of :class:`OctreeConv`, :obj:`OctreeGroupNorm`, and :obj:`Relu`.

    Please refer to :class:`ocnn.nn.OctreeConv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int, group: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.stride = stride
        self.conv = OctreeConv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.gn = OctreeGroupNorm(out_channels, group=group, nempty=nempty)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data, octree, depth)
        out = self.gn(out, octree, depth if self.stride == 1 else depth - 1)
        out = self.relu(out)
        return out


class OctreeDeconvGnRelu(nn.Module):
    r''' A sequence of :class:`OctreeDeconv`, :obj:`OctreeGroupNorm`, and :obj:`Relu`.

    Please refer to :class:`ocnn.nn.OctreeConv` for details on the parameters.
    '''

    def __init__(self, in_channels: int, out_channels: int, group: int,
                 kernel_size: List[int] = [3], stride: int = 1,
                 nempty: bool = False):
        super().__init__()
        self.stride = stride
        self.deconv = OctreeDeconv(
            in_channels, out_channels, kernel_size, stride, nempty)
        self.gn = OctreeGroupNorm(out_channels, group=group, nempty=nempty)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.deconv(data, octree, depth)
        out = self.gn(out, octree, depth if self.stride == 1 else depth + 1)
        out = self.relu(out)
        return out


class Conv1x1Gn(nn.Module):
    r''' A sequence of :class:`Conv1x1`, :class:`OctreeGroupNorm`.
    '''

    def __init__(self, in_channels: int, out_channels: int, group: int,
                 nempty: bool = False):
        super().__init__()
        self.conv = Conv1x1(in_channels, out_channels, use_bias=False)
        self.gn = OctreeGroupNorm(out_channels, group=group, nempty=nempty)

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data)
        out = self.gn(out, octree, depth)
        return out


class Conv1x1GnRelu(nn.Module):
    r''' A sequence of :class:`Conv1x1`, :class:`OctreeGroupNorm` and :class:`Relu`.
    '''

    def __init__(self, in_channels: int, out_channels: int, group: int,
                 nempty: bool = False):
        super().__init__()
        self.conv = Conv1x1(in_channels, out_channels, use_bias=False)
        self.gn = OctreeGroupNorm(out_channels, group=group, nempty=nempty)
        #self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU()

    def execute(self, data: jt.Var, octree: MyOctree, depth: int):
        out = self.conv(data)
        out = self.gn(out, octree, depth)
        out = self.relu(out)
        return out


class InputFeature(nn.Module):
    r''' Returns the initial input feature stored in octree.

    Refer to :func:`ocnn.octree.Octree.get_input_feature` for details.
    '''

    def __init__(self, feature: str = 'NDF', nempty: bool = False):
        super().__init__()
        self.nempty = nempty
        self.feature = feature.upper()

    def execute(self, octree: MyOctree):
        return octree.get_input_feature(self.feature, self.nempty)

    def extra_repr(self) -> str:
        return 'feature={}, nempty={}'.format(self.feature, self.nempty)    
