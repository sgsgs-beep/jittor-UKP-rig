import jittor as jt
import jittor.nn as nn
from src.scatter import scatter_mean
from MyOcnn.models import unet
from MyOcnn.modules.modules import InputFeature
from math import sqrt

class UNetModel(nn.Module):
    def __init__(self, feat_dim=128, num_joints=22):
        super(UNetModel, self).__init__()

        # 固定配置：你可以替换为参数传入
        self.flags = {
            "depth": 8,
            "in_channels": 7,
            "feat_dim" :feat_dim,
            "feature" : "NPD",
            "nempty": True,
            "interp": "nearest",
            "use_bn": True,
            "stages":3,
            "num_joints": num_joints
        }


        self.unet = unet.UNet(
            in_channels=self.flags["in_channels"],
            out_channels=128,
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty']
        )

        self.fc = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256,128)
        self.fc3 = nn.Linear(128, 52)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim = -1)
    
    def get_input_feature(self, octree):
        octree_feature = InputFeature(self.flags["feature"], self.flags["nempty"])
        data = octree_feature(octree)
        return data

    def execute(self, octree, points):
        data = self.get_input_feature(octree)
        query_pts = jt.concat([points.points, points.batch_id], dim=1)  # [N, 4]


        vertices_latent = self.unet(data, octree, octree.depth, query_pts)     # [N, C]
        

        batch_id = jt.squeeze(points.batch_id, 1).astype(jt.int32)               # [N]
        B = batch_id.unique().numel()
        C = vertices_latent.shape[1]
        K = len(batch_id)//B

        vertices_latent = vertices_latent.view(B, K, C)
        
        output = self.fc(vertices_latent)  # [B, K, C]
        output = self.relu(output)
        output = self.fc2(output)  # [B, K, num_joints]\
        output = self.relu(output)
        output = self.fc3(output)
        output = self.softmax(output)


       
        #output = output*1/2+0.5

        return output


# ✅ Factory method
def create_model(model_name='octunet', model_type=None):
    if model_name.lower() == 'octunet':
        return UNetModel()
    else:
        raise ValueError(f"Unknown model name: {model_name}")