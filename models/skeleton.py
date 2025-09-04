import torch
import torch.nn as nn
import ocnn
import torch_scatter

#from .MyOctformers.octformerseg import OctFormerSeg 

class OCNNModel(nn.Module):
    def __init__(self, feat_dim=3, output_channels=66):  # 22 joints × 3
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels

        # 固定配置：你可以替换为参数传入
        self.flags = {
            "depth": 8,
            "in_channels": 4,
            "segnet_out_channels" :128,
            "segnet_out_channels_2" :128,
            "feature" : "ND",
            "nout": 512,
            "nempty": False,
            "interp": "linear",
            "use_bn": True,
            "stages":3,
            "output_channels":66
        }

        # 使用 SegNet 提取点特征
        self.osegnet = ocnn.models.SegNet(
            in_channels = self.flags['in_channels'], 
            out_channels = self.flags['segnet_out_channels'],
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty'],
        )

        # 全连接层用于坐标预测或分类输出
        #self.fc = nn.Linear(self.flags["segnet_out_channels"], self.flags["segnet_out_channels_2"])
        self.fc = nn.Linear(self.flags["segnet_out_channels"], 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, self.flags["output_channels"])

    def get_input_feature(self, octree):
        octree_feature = ocnn.modules.InputFeature(self.flags["feature"], self.flags["nempty"])
        data = octree_feature(octree)
        return data
    
    def forward(self, octree, points):
        data = self.get_input_feature(octree)
        query_pts = torch.cat([points.points, points.batch_id], dim=1)  # [N, 4]

        logit = self.osegnet(data, octree, octree.depth, query_pts)     # [N, C]

        

        batch_id = points.batch_id.squeeze(1).long()                            # [N]
        # 用 scatter_max 分 batch 做 pooling
        B = batch_id.unique().numel()

        C = logit.shape[1]
  
        pooled = torch.full((B, C), float('-inf'), device=logit.device) # [B, C]
        #pooled, _ = torch_scatter.scatter_max(logit, batch_id, dim=0, out=pooled)
        pooled = torch_scatter.scatter_max(logit, batch_id, dim=0)
        output = self.fc(pooled)   # [B, output_channels]
        output = output.cpu()
        output = nn.BatchNorm1d(256)(output)
        output = nn.ReLU()(output)
        output = output.cuda()
        output = self.fc2(output)  
        output = output.cpu()
        output = nn.BatchNorm1d(128)(output)
        output = nn.ReLU()(output)
        output = output.cuda()
        output = self.fc3(output) 
        output = nn.Tanh()(output) 
        return output

class OCNNUnet(nn.Module):
    def __init__(self, feat_dim=3, output_channels=66):  # 22 joints × 3
        super().__init__()
        self.feat_dim = feat_dim
        self.output_channels = output_channels

        # 固定配置：你可以替换为参数传入
        self.flags = {
            "depth": 8,
            "in_channels": 7,
            "segnet_out_channels" :256,
            "feature" : "NDP",
            "nout": 256,
            "nempty": True,
            "interp": "nearest",
            "use_bn": True,
            "stages":3,
            "output_channels":66
        }

        # 使用 SegNet 提取点特征
        self.osegnet = ocnn.models.UNet(
            in_channels = self.flags['in_channels'], 
            out_channels = 256,#self.flags['segnet_out_channels'],
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty'],
        )

        self.osegnet2 = ocnn.models.UNet(
            in_channels = self.flags['in_channels'], 
            out_channels = self.flags['segnet_out_channels'],
            stages = self.flags['stages'],
            interp = self.flags['interp'],
            nempty = self.flags['nempty'],
        )

        # 全连接层用于坐标预测或分类输出
        #self.fc = nn.Linear(self.flags["segnet_out_channels"], self.flags["segnet_out_channels_2"])
        self.fc = nn.Linear(self.flags["segnet_out_channels"] *2, 128)
        self.fc2 = nn.Linear(128, 22)
        self.fc3 = nn.Linear(128, 1)
        self.fc4 = nn.Softmax(dim=1)
        self.fc5 = nn.Linear(64, 1)
        self.fc6 = nn.Sigmoid()


        self.classfi = nn.Linear(128, 128)
        self.classfi2 = nn.Linear(128, 128)
        self.classfi3 = nn.Linear(128, 66)

    def get_input_feature(self, octree):
        octree_feature = ocnn.modules.InputFeature(self.flags["feature"], self.flags["nempty"])
        data = octree_feature(octree)
        return data
    
    def forward(self, octree, points):
        data = self.get_input_feature(octree)
        query_pts = torch.cat([points.points, points.batch_id], dim=1)  # [N, 4]

        logit = self.osegnet(data, octree, octree.depth, query_pts)     # [N(点的数量1024) * B (batch size), C（feature size)]
        #logit2 = self.osegnet2(data, octree, octree.depth, query_pts)     # [N(点的数量1024) * B (batch size), C（feature size)]

        #logit = torch.cat([logit1, logit2], dim=1)  # [N * B, C * 2]

        print("logit.shape:", logit[0])
        print("logit_1.shape:", logit[8192])

        batch_id = points.batch_id.squeeze(1).long()                            # [N]
        # 用 scatter_max 分 batch 做 pooling
        B = batch_id.unique().numel()

        C = logit.shape[1]

        pooled = torch.full((B, C), float('-inf'), device=logit.device) # [B, C]   (16,256)
        #pooled, _ = torch_scatter.scatter_max(logit, batch_id, dim=0, out=pooled)
        pooled = torch_scatter.scatter_mean(logit, batch_id, dim=0)
        

        output = self.classfi(pooled)   # [B, output_channels]
        output = nn.ReLU()(output)
        output = self.classfi2(output)  # [B, 128]
        output = nn.ReLU()(output)
        output = self.classfi3(output)  # [B, 66]



        # classification = self.fc(logit) #(n * b , c)
        # classification = nn.ReLU()(classification) #(n * b, c)
        # classification = self.fc2(classification) #(n * b, 22)
        # classification = self.fc4(classification)  # Apply softmax along each row (n * b,22)
        # id = torch.argmax(classification, dim=1)  # [B]  # 获取每个batch的最大值索引 (n * b,1)


        # weight = self.fc(logit)
        # weight = nn.ReLU()(weight)  # (16,128)
        # weight = self.fc3(weight)  # (16,64)
        # weight = self.fc6(weight)  # (16,1)
        # weight = nn.Sigmoid()(weight)  # (16,1)
        # output = torch.cat([id.unsqueeze(1), weight], dim=1)  # [B, 2]  # 合并分类结果和权重


        return output


# ✅ Factory method
def create_model(model_name='ocnn', model_type=None):
    if model_name.lower() == 'ocnn':
        return OCNNModel()
    elif model_name.lower() == 'octunet':
        return OCNNUnet()
    else:
        raise ValueError(f"Unknown model name: {model_name}")