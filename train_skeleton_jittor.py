import jittor as jt
import numpy as np
import os
import argparse
import time
import random

from jittor import nn
from jittor import optim

from dataset.dataset_jittor import get_dataloader, transform
from dataset.sampler import SamplerMix
from dataset.exporter import Exporter
from models.skeleton_jittor import create_model
from models.metrics_jittor import J2J

from MyOcnn.MyOctree.MyOctree import MyOctree, Points


# Set Jittor flags
jt.flags.use_cuda = 1

def train(args):
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    log_file = os.path.join(args.output_dir, 'training_log.txt')

    def log_message(message):
        with open(log_file, 'a') as f:
            f.write(f"{message}\n")
        print(message)

    log_message(f"Starting training with parameters: {args}")

   

    model = create_model(
        model_name=args.model_name,
        model_type=args.model_type
    )

    if args.pretrained_model:
        log_message(f"Loading pretrained model from {args.pretrained_model}")
        model.load(args.pretrained_model)

    sampler = SamplerMix(num_samples = 8192, vertex_samples=4096)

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
        octree = MyOctree(args.octree_depth,  args.octree_full_depth)
        octree.build_octree(points)
        return octree

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()

        for batch_idx, data in enumerate(train_loader):
            #这里n是sample的数量，默认是1024
            vertices = data['vertices']  # [B, N, 3]
            joints = data['joints']      # [B, J, 3]
            normals = data['normals']     # [B, N, 3]
            #points = data['points']      # [B*N, 3] list
            points = []
            for i in range(vertices.shape[0]):
                points.append(Points(vertices[i], normals[i]))
                
            
            #points = [points[i * 8192:(i + 1) * 8192] for i in range(16)]

            # Generate an octree for each set of points
            octree_list = [points2octree(p) for p in points]
            # Process each octree individually
            octree = MyOctree.merge_octrees(octree_list)
            octree.construct_all_neigh()
            points = MyOctree.merge_points(points)


            outputs = model(octree, points)  # (batch size * point number, joint number)
            joints = joints.reshape(joints.shape[0], -1)

            loss = criterion(outputs, joints)

            optimizer.zero_grad()
            optimizer.backward(loss)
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
                    #f"LR: {optimizer.param_groups[0]['lr']:.6f}")
                      f"LR: {optimizer.lr:.6f}")

        if val_loader is not None and (epoch + 1) % args.val_freq == 0:
            #continue
            model.eval()
            val_loss = 0.0
            J2J_loss = 0.0
            show_id = np.random.randint(0, len(val_loader))

            for batch_idx, data in enumerate(val_loader):
                vertices = data['vertices']  # [B, N, 3]
                joints = data['joints']      # [B, J, 3]
                normals = data['normals']     # [B, N, 3]
                #points = data['points']      # [B*N, 3] list
                
                points = []
                for i in range(vertices.shape[0]):
                    points.append(Points(vertices[i], normals[i]))


                # Generate an octree for each set of points
                octree_list = [points2octree(p) for p in points]
                # Process each octree individually
                octree = MyOctree.merge_octrees(octree_list)
                octree.construct_all_neigh()
                points = MyOctree.merge_points(points)



                outputs = model(octree, points)  # (batch size, joint number * 3)
                
                joints = joints.reshape(joints.shape[0], -1)
                loss = criterion(outputs, joints)
                
                val_loss += loss.item()

            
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

                val_loss /= len(val_loader)
                J2J_loss /= len(val_loader)

                log_message(f"Validation Loss: {val_loss:.4f} J2J Loss: {J2J_loss:.4f}")

                if J2J_loss < best_loss:
                    best_loss = J2J_loss
                    model_path = os.path.join(args.output_dir, 'best_model.pkl')
                    model.save(model_path)
                    log_message(f"Saved best model with loss {best_loss:.4f} to {model_path}")
                
        if (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pkl')
            model.save(checkpoint_path)
            log_message(f"Saved checkpoint to {checkpoint_path}")

    final_model_path = os.path.join(args.output_dir, 'final_model.pkl')
    model.save(final_model_path)
    log_message(f"Training completed. Saved final model to {final_model_path}")
    

    return model, best_loss




def main():
    parser = argparse.ArgumentParser(description='Train a point cloud model')

    parser.add_argument('--train_data_list', type=str, required=True)
    parser.add_argument('--val_data_list', type=str, default='')
    parser.add_argument('--data_root', type=str, default='data')

    parser.add_argument('--model_name', type=str, default='octunet',
                        choices=['octunet'])
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'enhanced'])
    parser.add_argument('--pretrained_model', type=str, default='')

    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default = 10000)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['sgd', 'adam'])
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    parser.add_argument('--output_dir', type=str, default='output/skeleton')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=20)
    parser.add_argument('--val_freq', type=int, default=20)
    parser.add_argument('--octree_depth',type = int, default=11)
    parser.add_argument('--octree_full_depth',type = int, default=2)

    args = parser.parse_args()

    train(args)



def seed_all(seed):
    jt.set_global_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

if __name__ == '__main__':
    seed_all(123)
    main()




        
