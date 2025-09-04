import jittor as jt
import jittor.nn as nn
from typing import Dict

from MyOcnn.MyOctree import MyOctree
import MyOcnn.modules.modules as modules
import MyOcnn.modules.resblock as resblock
from MyOcnn.MyNN.octree_interp import OctreeInterp


class UNet(nn.Module):
    r''' Octree-based UNet for segmentation.
    '''

    def __init__(self, in_channels: int, out_channels: int, interp: str = 'linear',
                 nempty: bool = False, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nempty = nempty
        self.config_network()
        self.encoder_stages = len(self.encoder_blocks)
        self.decoder_stages = len(self.decoder_blocks)

        # encoder
        self.conv1 = modules.OctreeConvBnRelu(
            in_channels, self.encoder_channel[0], nempty=nempty)
        self.downsample = nn.ModuleList([modules.OctreeConvBnRelu(
            self.encoder_channel[i], self.encoder_channel[i+1], kernel_size=[2],
            stride=2, nempty=nempty) for i in range(self.encoder_stages)])
        self.encoder = nn.ModuleList([resblock.OctreeResBlocks(
            self.encoder_channel[i+1], self.encoder_channel[i + 1],
            self.encoder_blocks[i], self.bottleneck, nempty, self.resblk)
            for i in range(self.encoder_stages)])

        # decoder
        channel = [self.decoder_channel[i+1] + self.encoder_channel[-i-2]
                   for i in range(self.decoder_stages)]
        self.upsample = nn.ModuleList([modules.OctreeDeconvBnRelu(
            self.decoder_channel[i], self.decoder_channel[i+1], kernel_size=[2],
            stride=2, nempty=nempty) for i in range(self.decoder_stages)])
        self.decoder = nn.ModuleList([resblock.OctreeResBlocks(
            channel[i], self.decoder_channel[i+1],
            self.decoder_blocks[i], self.bottleneck, nempty, self.resblk)
            for i in range(self.decoder_stages)])

        # header
        # channel = self.decoder_channel[self.decoder_stages]
        self.octree_interp = OctreeInterp(interp, nempty)
        # self.header = nn.Sequential(
        #     modules.Conv1x1BnRelu(self.decoder_channel[-1], self.decoder_channel[-1]),
        #     modules.Conv1x1(self.decoder_channel[-1], self.out_channels, use_bias=True))

    def config_network(self):
        r''' Configure the network channels and Resblock numbers.
        '''
        #self.encoder_channel = [32, 32, 64, 128, 256]
        #self.decoder_channel = [256, 256, 128, 96, 96]
        self.encoder_channel = [32, 64, 128, 256, 512]
        self.decoder_channel = [512, 256, 256, 128, 128]
        self.encoder_blocks = [2, 3, 4, 6]
        self.decoder_blocks = [2, 2, 2, 2]
        self.head_channel = 64
        self.bottleneck = 1
        self.resblk = resblock.OctreeResBlock2

    def unet_encoder(self, data: jt.Var, octree: MyOctree, depth: int):
        r''' The encoder of the U-Net. 
        '''
        convd = dict()
        convd[depth] = self.conv1(data, octree, depth)
        for i in range(self.encoder_stages):
            d = depth - i
            conv = self.downsample[i](convd[d], octree, d)
            convd[d - 1] = self.encoder[i](conv, octree, d - 1)
        return convd

    def unet_decoder(self, convd: Dict[int, jt.Var], octree: MyOctree, depth: int):
        r''' The decoder of the U-Net. 
        '''
        deconv = convd[depth]
        for i in range(self.decoder_stages):
            d = depth + i
            deconv = self.upsample[i](deconv, octree, d)
            deconv = jt.concat([convd[d + 1], deconv], dim=1)  # skip connections
            deconv = self.decoder[i](deconv, octree, d + 1)
        return deconv

    def execute(self, data: jt.Var, octree: MyOctree, depth: int,
                query_pts: jt.Var):
        r''''''

        convd = self.unet_encoder(data, octree, depth)
        deconv = self.unet_decoder(convd, octree, depth - self.encoder_stages)


        interp_depth = depth - self.encoder_stages + self.decoder_stages
        feature = self.octree_interp(deconv, octree, interp_depth, query_pts)
        #feature = self.header(feature)
        return feature
