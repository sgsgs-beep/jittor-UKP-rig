import jittor as jt
import jittor.nn as nn
from src.scatter import scatter_mean
from MyOcnn.models import unet
from MyOcnn.modules.modules import InputFeature
class OCNNUnet(nn.Module):
    def __init__(self, feat_dim=3, output_channels=66):  # 22 joints × 3
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels

        # 固定配置：你可以替换为参数传入
        self.flags = {
            "depth": 8,
            "in_channels": 7,
            "segnet_out_channels" :128,
            "feature" : "NDP",
            "nout": 256,
            "nempty": True,
            "interp": "nearest",
            "use_bn": True,
            "stages":3,
            "output_channels":66
        }

        # 使用 SegNet 提取点特征
        self.osegnet = unet.UNet(
            in_channels = self.flags['in_channels'], 
            out_channels = 128,#self.flags['segnet_out_channels'],
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty'],
        )

        self.classfi = nn.Linear(128, 256)
        self.classfi2 = nn.Linear(256, 256)
        self.classfi3 = nn.Linear(256, 156)
        self.relu = nn.ReLU()
    
    

    def get_input_feature(self, octree):
        octree_feature = InputFeature(self.flags["feature"], self.flags["nempty"])
        data = octree_feature(octree)
        return data
    
    def execute(self, octree, points):
        data = self.get_input_feature(octree)
        query_pts = jt.concat([points.points, points.batch_id], dim=1)  # [N, 4]

        logit = self.osegnet(data, octree, octree.depth, query_pts)     # [N(点的数量1024) * B (batch size), C（feature size)]
        batch_id = jt.squeeze(points.batch_id, 1).cast(jt.int32) # [N, 1] -> [N]
        B = batch_id.unique().numel()

        C = logit.shape[1]

        pooled = jt.full((B, C), float('-inf')) # [B, C]   (16,256)
        pooled = scatter_mean(logit, batch_id, dim=0)

        output = self.classfi(pooled)   # [B, output_channels]
        output = self.relu(output)  # [B, 128]s
        output = self.classfi2(output)  # [B, 128]
        output = self.relu(output)  # [B, 128]
        output = self.classfi3(output)  # [B, 66]

        return output

class OCNNUnet2(nn.Module):
    def __init__(self, feat_dim=3, output_channels=66):  # 22 joints × 3
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels

        # 固定配置：你可以替换为参数传入
        self.flags = {
            "depth": 8,
            "in_channels": 7,
            "segnet_out_channels" :128,
            "feature" : "NDP",
            "nout": 256,
            "nempty": True,
            "interp": "nearest",
            "use_bn": True,
            "stages":3,
            "output_channels":66
        }

        # 使用 SegNet 提取点特征
        self.osegnet = unet.UNet(
            in_channels = self.flags['in_channels'], 
            out_channels = 128,#self.flags['segnet_out_channels'],
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty'],
        )

        self.classfi = nn.Linear(128, 256)
        self.classfi2 = nn.Linear(256, 128)
        self.classfi3 = nn.Linear(128, 52)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim = -1)

        self.classfi4 = nn.Linear(128, 256)
        self.classfi5 = nn.Linear(256, 256)
        self.classfi6 = nn.Linear(256, 156)
    
    

    def get_input_feature(self, octree):
        octree_feature = InputFeature(self.flags["feature"], self.flags["nempty"])
        data = octree_feature(octree)
        return data
    
    def execute(self, octree, points):
        data = self.get_input_feature(octree)
        query_pts = jt.concat([points.points, points.batch_id], dim=1)  # [N, 4]

        feature = self.osegnet(data, octree, octree.depth, query_pts)     # [N(点的数量1024) * B (batch size), C（feature size)]
        batch_id = jt.squeeze(points.batch_id, 1).cast(jt.int32) # [N, 1] -> [N]
        B = batch_id.unique().numel()
        C = feature.shape[1]
        K = len(batch_id)//B

        skin_output = feature.view(B, K, C)      # [B, N, F]

        skin_output = self.classfi(skin_output)
        skin_output = self.relu(skin_output)
        skin_output = self.classfi2(skin_output)
        skin_output = self.relu(skin_output)
        skin_output = self.classfi3(skin_output)  # [B, N, 52]
        skin_output = self.softmax(skin_output)   # [B, N, 52]

        #feature = feature.permute(0, 2, 1)  # Change shape from [B, N, F] to [B, F, N]
        #joint_output = jt.matmul(feature, skin_output)  # Perform matrix multiplication for each B
        #joint_output = joint_output.permute(0, 2, 1)  # Change shape from [B, F, 52] to [B, 52, F]



        pooled = jt.full((B, C), float('-inf')) # [B, C]   (16,256)
        pooled = scatter_mean(feature, batch_id, dim=0)
        
        joint_output = self.classfi4(pooled)
        joint_output = self.relu(joint_output)
        joint_output = self.classfi5(joint_output)
        joint_output = self.relu(joint_output)
        joint_output = self.classfi6(joint_output)  # [B, N, 22]

        return {"joint_output": joint_output, "skin_output": skin_output}



    



# ✅ Factory method
def create_model(model_name='octunet', model_type=None):
    if model_name.lower() == 'octunet':
        return OCNNUnet()
    elif model_name.lower() == 'octunet2':
        return OCNNUnet2()
    else:
        raise ValueError(f"Unknown model name: {model_name}")