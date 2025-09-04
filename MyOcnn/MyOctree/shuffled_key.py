# --------------------------------------------------------
# Octree-based Sparse Convolutional Neural Networks
# Copyright (c) 2022 Peng-Shuai Wang <wangps@hotmail.com>
# Licensed under The MIT License [see LICENSE for details]
# Written by Peng-Shuai Wang
# --------------------------------------------------------

#import torch
import jittor as jt
from typing import Optional, Union


class KeyLUT:

  def __init__(self):
    # r256 = jt.arange(256, dtype=jt.int64)
    # r512 = jt.arange(512, dtype=jt.int64)
    # zero = jt.zeros(256, dtype=jt.int64)
    r256 = jt.arange(256, dtype=jt.int32)
    r512 = jt.arange(512, dtype=jt.int32)
    zero = jt.zeros(256, dtype=jt.int32)
    #device = torch.device('cpu')
    print("11111")
    self._encode = (self.xyz2key(r256, zero, zero, 8),
                             self.xyz2key(zero, r256, zero, 8),
                             self.xyz2key(zero, zero, r256, 8))
    print("22222")
    self._decode = (self.key2xyz(r512, 9))

#   def encode_lut(self, device=torch.device('cpu')):
#     if device not in self._encode:
#       cpu = torch.device('cpu')
#       self._encode[device] = tuple(e.to(device) for e in self._encode[cpu])
#     return self._encode[device]

  def encode_lut(self):
    # if device not in self._encode:
    #     cpu = torch.device('cpu')
    #     self._encode[device] = tuple(e.to(device) for e in self._encode[cpu])
    return self._encode

  def decode_lut(self):
    # if device not in self._decode:
    #   cpu = torch.device('cpu')
    #   self._decode[device] = tuple(e.to(device) for e in self._decode[cpu])
   return self._decode

  def xyz2key(self, x, y, z, depth):
    key = jt.zeros_like(x)
    for i in range(depth):
      mask = 1 << i
      key = (key | ((x & mask) << (2 * i + 2)) |
                   ((y & mask) << (2 * i + 1)) |
                   ((z & mask) << (2 * i + 0)))
    return key

  def key2xyz(self, key, depth):
    x = jt.zeros_like(key)
    y = jt.zeros_like(key)
    z = jt.zeros_like(key)
    for i in range(depth):
      x = x | ((key & (1 << (3 * i + 2))) >> (2 * i + 2))
      y = y | ((key & (1 << (3 * i + 1))) >> (2 * i + 1))
      z = z | ((key & (1 << (3 * i + 0))) >> (2 * i + 0))
    return x, y, z


_key_lut = KeyLUT()


def xyz2key(x: jt.Var, y: jt.Var, z: jt.Var,
            b: Optional[Union[jt.Var, int]] = None, depth: int = 16):
  r'''Encodes :attr:`x`, :attr:`y`, :attr:`z` coordinates to the shuffled keys
  based on pre-computed look up tables. The speed of this function is much
  faster than the method based on for-loop.

  Args:
    x (torch.Tensor): The x coordinate.
    y (torch.Tensor): The y coordinate.
    z (torch.Tensor): The z coordinate.
    b (torch.Tensor or int): The batch index of the coordinates, and should be 
        smaller than 32768. If :attr:`b` is :obj:`torch.Tensor`, the size of
        :attr:`b` must be the same as :attr:`x`, :attr:`y`, and :attr:`z`.
    depth (int): The depth of the shuffled key, and must be smaller than 17 (< 17).
  '''

  EX, EY, EZ = _key_lut.encode_lut()
  #x, y, z = x.astype(jt.int64), y.astype(jt.int64), z.astype(jt.int64)
  x, y, z = x.astype(jt.int32), y.astype(jt.int32), z.astype(jt.int32)
  mask = 255 if depth > 8 else (1 << depth) - 1
  key = EX[x & mask] | EY[y & mask] | EZ[z & mask]
  if depth > 8:
    mask = (1 << (depth-8)) - 1
    key16 = EX[(x >> 8) & mask] | EY[(y >> 8) & mask] | EZ[(z >> 8) & mask]
    #key = key16 << 24 | key
    key = key16 << 12 | key

  if b is not None:
    #b = b.astype(jt.int64)
    b = b.astype(jt.int32)    
    #key = b << 48 | key
    key = b << 24 | key

  return key



def key2xyz(key: jt.Var, depth: int = 16):
  r'''Decodes the shuffled key to :attr:`x`, :attr:`y`, :attr:`z` coordinates
  and the batch index based on pre-computed look up tables.

  Args:
    key (torch.Tensor): The shuffled key.
    depth (int): The depth of the shuffled key, and must be smaller than 17 (< 17).
  '''

  DX, DY, DZ = _key_lut.decode_lut()
  x, y, z = jt.zeros_like(key), jt.zeros_like(key), jt.zeros_like(key)

  #b = key >> 48
  b = key >> 24
  #key = key & ((1 << 48) - 1)
  key = key & ((1 << 24) - 1)

  n = (depth + 2) // 3
  for i in range(n):
    k = key >> (i * 9) & 511
    x = x | (DX[k] << (i * 3))
    y = y | (DY[k] << (i * 3))
    z = z | (DZ[k] << (i * 3))

  return x, y, z, b