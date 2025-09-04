import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import numpy as np
import os
import argparse
import time
import random

from dataset.dataset import get_dataloader, transform
from dataset.sampler import SamplerMix
from dataset.exporter import Exporter
from models.skeleton import create_model
from models.metrics import J2J

import ocnn


def train(args):
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    log_file = os.path.join(args.output_dir, 'training_log.txt')

    def log_message(message):
        with open(log_file, 'a') as f:
            f.write(f"{message}\n")
        print(message)

    log_message(f"Starting training with parameters: {args}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(
        model_name=args.model_name,
        model_type=args.model_type
    ).to(device)

    sampler = SamplerMix(num_samples = 8192, vertex_samples=4096)

    if args.pretrained_model:
        log_message(f"Loading pretrained model from {args.pretrained_model}")
        model.load_state_dict(torch.load(args.pretrained_model, map_location=device))

    if args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate,
                              momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate,
                               weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    criterion = nn.MSELoss()

    train_loader = get_dataloader(
        data_root=args.data_root,
        data_list=args.train_data_list,
        train=True,
        batch_size=args.batch_size,
        shuffle=True,
        sampler=sampler,
        transform=transform,
    )

    val_loader = get_dataloader(
        data_root=args.data_root,
        data_list=args.val_data_list,
        train=False,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        transform=transform,
    ) if args.val_data_list else None

    best_loss = float('inf')
    
    def points2octree(points):
        # points: [N, 3], float tensor on GPU
        octree = ocnn.octree.Octree(args.octree_depth,  args.octree_full_depth,device = points.device)
        octree.build_octree(points)
        return octree

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()

        for batch_idx, data in enumerate(train_loader):
            #这里n是sample的数量，默认是1024
            vertices = data['vertices'].to(device)  # [B, N, 3]
            joints = data['joints'].to(device)      # [B, J, 3]
            points = data['points'].to(device)      # [B*N, 3] list
            
            points = [points[i * 8192:(i + 1) * 8192] for i in range(16)]

            # Generate an octree for each set of points
            octree_list = [points2octree(p) for p in points]
            # Process each octree individually
            octree = ocnn.octree.merge_octrees(octree_list)
            octree.construct_all_neigh()
            points = ocnn.octree.merge_points(points)


            # octree = points2octree(points)
            # octree.construct_all_neigh()

            outputs = model(octree, points)  # (batch size * point number, joint number)
            #outputs = outputs.view(outputs.shape[0], -1, 3)  # Reshape outputs to (batch size, joint number, 3)
            
            #Ensure outputs can be reshaped to (batch size, 1024, 3)
            #outputs = outputs.view(-1, 1024, 22) # (batch size, point number, joint number)

            # # Create a mask tensor for all joints in the batch
            # masks = (outputs[:, :, 0].unsqueeze(-1) == torch.arange(22, device=outputs.device).unsqueeze(0).unsqueeze(0))  # [B, N, 22]
            # weights = outputs[:, :, 1].unsqueeze(-1) * masks.float()  # [B, N, 22]
            
            # # Optimized computation of outputs using broadcasting
            # weights_sum = torch.sum(weights, dim=1, keepdim=True) + 1e-8  # [B, 1, 22], add epsilon to avoid division by zero
            # weighted_vertices = torch.sum(weights.unsqueeze(-1) * vertices.unsqueeze(2), dim=1)  # [B, 22, 3]
            # outputs = weighted_vertices / weights_sum.transpose(1, 2)  # [B, 22, 3]
            
            


###################训练可视化
            chakan = outputs.view(outputs.shape[0], 22, 3)
            # Create directory if it doesn't exist
            output_dir = "/home/jiangkairui/work/JittorRig_UKP/PytorchRig/chakan"
            os.makedirs(output_dir, exist_ok=True)

            # Save chakan[5] as an OBJ file
            with open(os.path.join(output_dir, "chakan_5.obj"), "w") as obj_file:
                for vertex in chakan[0]:
                    obj_file.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")

            with open(os.path.join(output_dir, "joint.obj"), "w") as joint_file:
                        for joint in joints[0]:
                            joint_file.write(f"v {joint[0]:.6f} {joint[1]:.6f} {joint[2]:.6f}\n")
                    
            # outputs = outputs.reshape(outputs.shape[0], -1)  # Flatten outputs to [B, 22*3]
            joints = joints.reshape(joints.shape[0], -1)

            loss = criterion(outputs, joints)

            # # Compute the Euclidean distance between joints and outputs
            # loss = torch.sqrt(((outputs - joints) ** 2).sum(dim=-1)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (batch_idx + 1) % args.print_freq == 0 or (batch_idx + 1) == len(train_loader):
                log_message(f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                            f"Loss: {loss.item():.4f}")

        train_loss /= len(train_loader)
        epoch_time = time.time() - start_time

        log_message(f"Epoch [{epoch+1}/{args.epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Time: {epoch_time:.2f}s "
                    f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_loader is not None and (epoch + 1) % args.val_freq == 0:
            #continue
            model.eval()
            val_loss = 0.0
            J2J_loss = 0.0
            show_id = np.random.randint(0, len(val_loader))

            with torch.no_grad():
                for batch_idx, data in enumerate(val_loader):
                    vertices = data['vertices'].to(device)  # [B, N, 3]
                    joints = data['joints'].to(device)      # [B, J, 3]
                    points = data['points'].to(device)      # [B, N, 3]
                    
                    points_list = []
                    for i in range(16):
                        points_list.append(points[i * 8192:(i + 1) * 8192])
                    points = points_list

                    # Generate an octree for each set of points
                    octree_list = [points2octree(p) for p in points]
                    # Process each octree individually
                    octree = ocnn.octree.merge_octrees(octree_list)
                    octree.construct_all_neigh()
                    points = ocnn.octree.merge_points(points)

                    # octree = points2octree(points)
                    # octree.construct_all_neigh()

                    outputs = model(octree, points)  # (batch size, joint number * 3)
                    #outputs = outputs.view(outputs.shape[0], -1, 3)  # Reshape outputs to (batch size, joint number, 3)
                    
                    #Ensure outputs can be reshaped to (batch size, 1024, 3)
                    #outputs = outputs.view(-1, 1024, 22) # (batch size, point number, joint number)

                #    # Create a mask tensor for all joints in the batch
                #     masks = (outputs[:, :, 0].unsqueeze(-1) == torch.arange(22, device=outputs.device).unsqueeze(0).unsqueeze(0))  # [B, N, 22]
                #     weights = outputs[:, :, 1].unsqueeze(-1) * masks.float()  # [B, N, 22]
                    
                #     # Optimized computation of outputs using broadcasting
                #     weights_sum = torch.sum(weights, dim=1, keepdim=True) + 1e-8  # [B, 1, 22], add epsilon to avoid division by zero
                #     weighted_vertices = torch.sum(weights.unsqueeze(-1) * vertices.unsqueeze(2), dim=1)  # [B, 22, 3]
                #     outputs = weighted_vertices / weights_sum.transpose(1, 2)


        ####################训练可视化
                    # chakan = outputs.view(outputs.shape[0], 22, 3)
                    # # Create directory if it doesn't exist
                    # output_dir = "/home/jiangkairui/work/JittorRig_UKP/PytorchRig/chakan"
                    # os.makedirs(output_dir, exist_ok=True)

                    # # Save chakan[5] as an OBJ file
                    # with open(os.path.join(output_dir, "chakan_5.obj"), "w") as obj_file:
                    #     for vertex in chakan[5]:
                    #         obj_file.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")

                    # with open(os.path.join(output_dir, "joint.obj"), "w") as joint_file:
                    #             for joint in joints[5]:
                    #                 joint_file.write(f"v {joint[0]:.6f} {joint[1]:.6f} {joint[2]:.6f}\n")
                            
                   # outputs = outputs2.reshape(outputs2.shape[0], -1)  # Flatten outputs to [B, 22*3]

                    joints = joints.reshape(joints.shape[0], -1)
                    loss = criterion(outputs, joints)
                    
                    # loss = torch.sqrt(((outputs - joints) ** 2).sum(dim=-1)).mean()
                    val_loss += loss.item()

                    #joints = joints.reshape(outputs.shape[0], -1, 3)  # Reshape joints to (batch size, joint number, 3)

                    if vertices.ndim == 3:
                        vertices = vertices.permute(0, 2, 1)

                    for i in range(outputs.shape[0]):
                        pred_joints = outputs[i].reshape(-1, 3)
                        true_joints = joints[i].reshape(-1, 3)
                        J2J_loss += J2J(pred_joints.cpu(), true_joints.cpu()) / outputs.shape[0]

                    if batch_idx == show_id:
                        exporter = Exporter()
                        from dataset.format import parents
                        os.makedirs(f"tmp/skeleton/epoch_{epoch}", exist_ok=True)
                        exporter._render_skeleton(f"tmp/skeleton/epoch_{epoch}/skeleton_ref.png",
                                                  joints[0].cpu().reshape(-1, 3).numpy(), parents)
                        exporter._render_skeleton(f"tmp/skeleton/epoch_{epoch}/skeleton_pred.png",
                                                  outputs[0].cpu().reshape(-1, 3).numpy(), parents)
                        exporter._render_pc(f"tmp/skeleton/epoch_{epoch}/vertices.png",
                                            vertices[0].permute(1, 0).cpu().numpy())
                        # Save outputs and joints to text files
                        os.makedirs(f"tmp/skeleton/epoch_{epoch}", exist_ok=True)
                        # Save outputs[0] as an OBJ file
                        with open(f"tmp/skeleton/epoch_{epoch}/outputs_batch_{batch_idx}.obj", "w") as obj_file:
                            for vertex in outputs[0].reshape(-1, 3).cpu().numpy():
                                obj_file.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")

                        # Save joints[0] as an OBJ file
                        with open(f"tmp/skeleton/epoch_{epoch}/joints_batch_{batch_idx}.obj", "w") as obj_file:
                            for joint in joints[0].reshape(-1, 3).cpu().numpy():
                                obj_file.write(f"v {joint[0]:.6f} {joint[1]:.6f} {joint[2]:.6f}\n")
                        # np.savetxt(f"tmp/skeleton/epoch_{epoch}/outputs_batch_{batch_idx}.txt", 
                        #            outputs.cpu().numpy(), fmt="%.6f")
                        # np.savetxt(f"tmp/skeleton/epoch_{epoch}/joints_batch_{batch_idx}.txt", 
                        #            joints.cpu().numpy(), fmt="%.6f")

                val_loss /= len(val_loader)
                J2J_loss /= len(val_loader)

                log_message(f"Validation Loss: {val_loss:.4f} J2J Loss: {J2J_loss:.4f}")

                # best_loss = J2J_loss
                # model_path = os.path.join(args.output_dir, 'best_model.pt')
                # torch.save(model.state_dict(), model_path)
                # log_message(f"Saved best model with loss {best_loss:.4f} to {model_path}")

                if J2J_loss < best_loss:
                    best_loss = J2J_loss
                    model_path = os.path.join(args.output_dir, 'best_model.pt')
                    torch.save(model.state_dict(), model_path)
                    log_message(f"Saved best model with loss {best_loss:.4f} to {model_path}")

        if (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            log_message(f"Saved checkpoint to {checkpoint_path}")

    final_model_path = os.path.join(args.output_dir, 'final_model.pt')
    torch.save(model.state_dict(), final_model_path)
    log_message(f"Training completed. Saved final model to {final_model_path}")

    return model, best_loss


def main():
    parser = argparse.ArgumentParser(description='Train a point cloud model')

    parser.add_argument('--train_data_list', type=str, required=True)
    parser.add_argument('--val_data_list', type=str, default='')
    parser.add_argument('--data_root', type=str, default='data')

    parser.add_argument('--model_name', type=str, default='pct',
                        choices=['pct', 'pct2', 'custom_pct', 'skeleton', 'ocnn', 'octunet'])
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'enhanced'])
    parser.add_argument('--pretrained_model', type=str, default='')

    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--epochs', type=int, default = 2000)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['sgd', 'adam'])
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    parser.add_argument('--output_dir', type=str, default='output/skeleton')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--val_freq', type=int, default=1)
    parser.add_argument('--octree_depth',type = int, default=11)
    parser.add_argument('--octree_full_depth',type = int, default=2)

    args = parser.parse_args()

    train(args)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    seed_all(123)
    main()









# import jittor as jt
# import numpy as np
# import os
# import argparse
# import time
# import random

# from jittor import nn
# from jittor import optim

# from dataset.dataset import get_dataloader, transform
# from dataset.sampler import SamplerMix
# from dataset.exporter import Exporter
# from models.skeleton import create_model

# from models.metrics import J2J

# # Set Jittor flags
# jt.flags.use_cuda = 1

# def train(args):
#     """
#     Main training function
    
#     Args:
#         args: Command line arguments
#     """
#     # Create output directory if it doesn't exist
#     if not os.path.exists(args.output_dir):
#         os.makedirs(args.output_dir)
    
#     # Set up logging
#     log_file = os.path.join(args.output_dir, 'training_log.txt')
    
#     def log_message(message):
#         """Helper function to log messages to file and print to console"""
#         with open(log_file, 'a') as f:
#             f.write(f"{message}\n")
#         print(message)
    
#     # Log training parameters
#     log_message(f"Starting training with parameters: {args}")
    
#     # Create model
#     model = create_model(
#         model_name=args.model_name,
#         model_type=args.model_type
#     )
    
#     sampler = SamplerMix(num_samples=1024, vertex_samples=512)
    
#     # Load pre-trained model if specified
#     if args.pretrained_model:
#         log_message(f"Loading pretrained model from {args.pretrained_model}")
#         model.load(args.pretrained_model)
    
#     # Create optimizer
#     if args.optimizer == 'sgd':
#         optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
#     elif args.optimizer == 'adam':
#         optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
#     else:
#         raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
#     # Create loss function
#     criterion = nn.MSELoss()
    
#     # Create dataloaders
#     train_loader = get_dataloader(
#         data_root=args.data_root,
#         data_list=args.train_data_list,
#         train=True,
#         batch_size=args.batch_size,
#         shuffle=True,
#         sampler=sampler,
#         transform=transform,
#     )
    
#     if args.val_data_list:
#         val_loader = get_dataloader(
#             data_root=args.data_root,
#             data_list=args.val_data_list,
#             train=False,
#             batch_size=args.batch_size,
#             shuffle=False,
#             sampler=sampler,
#             transform=transform,
#         )
#     else:
#         val_loader = None
    
#     # Training loop
#     best_loss = 99999999
#     for epoch in range(args.epochs):
#         # Training phase
#         model.train()
#         train_loss = 0.0
        
#         start_time = time.time()
#         for batch_idx, data in enumerate(train_loader):
#             # Get data and labels
#             vertices, joints = data['vertices'], data['joints']
            
#             vertices = vertices.permute(0, 2, 1)  # [B, 3, N]

#             outputs = model(vertices)
#             joints = joints.reshape(outputs.shape[0], -1)
#             loss = criterion(outputs, joints)
            
#             # Backward pass and optimize
#             optimizer.zero_grad()
#             optimizer.backward(loss)
#             optimizer.step()
            
#             # Calculate statistics
#             train_loss += loss.item()
            
#             # Print progress
#             if (batch_idx + 1) % args.print_freq == 0 or (batch_idx + 1) == len(train_loader):
#                 log_message(f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
#                            f"Loss: {loss.item():.4f}")
        
#         # Calculate epoch statistics
#         train_loss /= len(train_loader)
#         epoch_time = time.time() - start_time
        
#         log_message(f"Epoch [{epoch+1}/{args.epochs}] "
#                    f"Train Loss: {train_loss:.4f} "
#                    f"Time: {epoch_time:.2f}s "
#                    f"LR: {optimizer.lr:.6f}")

#         # Validation phase
#         if val_loader is not None and (epoch + 1) % args.val_freq == 0:
#             model.eval()
#             val_loss = 0.0
#             J2J_loss = 0.0
            
#             show_id = np.random.randint(0, len(val_loader))
#             for batch_idx, data in enumerate(val_loader):
#                 # Get data and labels
#                 vertices, joints = data['vertices'], data['joints']
#                 joints = joints.reshape(joints.shape[0], -1)
                
#                 # Reshape input if needed
#                 if vertices.ndim == 3:  # [B, N, 3]
#                     vertices = vertices.permute(0, 2, 1)  # [B, 3, N]
                
#                 # Forward pass
#                 outputs = model(vertices)
#                 loss = criterion(outputs, joints)
                
#                 # export render results
#                 if batch_idx == show_id:
#                     exporter = Exporter()
#                     # export every joint's corresponding skinning
#                     from dataset.format import parents
#                     exporter._render_skeleton(path=f"tmp/skeleton/epoch_{epoch}/skeleton_ref.png", joints=joints[0].numpy().reshape(-1, 3), parents=parents)
#                     exporter._render_skeleton(path=f"tmp/skeleton/epoch_{epoch}/skeleton_pred.png", joints=outputs[0].numpy().reshape(-1, 3), parents=parents)
#                     exporter._render_pc(path=f"tmp/skeleton/epoch_{epoch}/vertices.png", vertices=vertices[0].permute(1, 0).numpy())

#                 val_loss += loss.item()
#                 for i in range(outputs.shape[0]):
#                     J2J_loss += J2J(outputs[i].reshape(-1, 3), joints[i].reshape(-1, 3)).item() / outputs.shape[0]
            
#             # Calculate validation statistics
#             val_loss /= len(val_loader)
#             J2J_loss /= len(val_loader)
            
#             log_message(f"Validation Loss: {val_loss:.4f} J2J Loss: {J2J_loss:.4f}")
            
#             # Save best model
#             if J2J_loss < best_loss:
#                 best_loss = J2J_loss
#                 model_path = os.path.join(args.output_dir, 'best_model.pkl')
#                 model.save(model_path)
#                 log_message(f"Saved best model with loss {best_loss:.4f} to {model_path}")
        
#         # Save checkpoint
#         if (epoch + 1) % args.save_freq == 0:
#             checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pkl')
#             model.save(checkpoint_path)
#             log_message(f"Saved checkpoint to {checkpoint_path}")
    
#     # Save final model
#     final_model_path = os.path.join(args.output_dir, 'final_model.pkl')
#     model.save(final_model_path)
#     log_message(f"Training completed. Saved final model to {final_model_path}")
    
#     return model, best_loss

# def main():
#     """Parse arguments and start training"""
#     parser = argparse.ArgumentParser(description='Train a point cloud model')
    
#     # Dataset parameters
#     parser.add_argument('--train_data_list', type=str, required=True,
#                         help='Path to the training data list file')
#     parser.add_argument('--val_data_list', type=str, default='',
#                         help='Path to the validation data list file')
#     parser.add_argument('--data_root', type=str, default='data',
#                         help='Root directory for the data files')
    
#     # Model parameters
#     parser.add_argument('--model_name', type=str, default='pct',
#                         choices=['pct', 'pct2', 'custom_pct', 'skeleton'],
#                         help='Model architecture to use')
#     parser.add_argument('--model_type', type=str, default='standard',
#                         choices=['standard', 'enhanced'],
#                         help='Model type for skeleton model')
#     parser.add_argument('--pretrained_model', type=str, default='',
#                         help='Path to pretrained model')
    
#     # Training parameters
#     parser.add_argument('--batch_size', type=int, default=16,
#                         help='Batch size for training')
#     parser.add_argument('--epochs', type=int, default=100,
#                         help='Number of training epochs')
#     parser.add_argument('--optimizer', type=str, default='adam',
#                         choices=['sgd', 'adam'],
#                         help='Optimizer to use')
#     parser.add_argument('--learning_rate', type=float, default=0.00001,
#                         help='Initial learning rate')
#     parser.add_argument('--weight_decay', type=float, default=1e-4,
#                         help='Weight decay (L2 penalty)')
#     parser.add_argument('--momentum', type=float, default=0.9,
#                         help='Momentum for SGD optimizer')
    
#     # Output parameters
#     parser.add_argument('--output_dir', type=str, default='output/skeleton',
#                         help='Directory to save output files')
#     parser.add_argument('--print_freq', type=int, default=10,
#                         help='Print frequency')
#     parser.add_argument('--save_freq', type=int, default=10,
#                         help='Save frequency')
#     parser.add_argument('--val_freq', type=int, default=1,
#                         help='Validation frequency')
    
#     args = parser.parse_args()
    
#     # Start training
#     train(args)

# def seed_all(seed):
#     jt.set_global_seed(seed)
#     np.random.seed(seed)
#     random.seed(seed)

# if __name__ == '__main__':
#     seed_all(123)
#     main()