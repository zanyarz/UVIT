# this is a code for training timm.models.vit_base_patch16_224 on imagenet dataset
# the path to dataset is: /imagenet/train and /imagenet/val

import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import torch.multiprocessing as mp
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from PIL import Image
from timm import create_model
from timm.data import resolve_data_config
from timm.utils import AverageMeter, accuracy

from tqdm import tqdm
import os
import argparse
import pickle
import json
import pandas as pd
import numpy as np

#HACK THE ORDER: make sure the copying hack command is run to copy unified modules to timm models
import timm.models.vision_transformer as vit_models
import timm.models.unified_vision_transformer as uvit_models

# Define the configuration for training
model_name = 'vit_base_patch16_224'  # Choose the ViT model architecture
batch_size = 64
num_epochs = 50
lr = 0.001
momentum = 0.9
weight_decay = 1e-4
num_classes = 1000  # Number of ImageNet classes
data_dir = '/imagenet/train'  # Path to the ImageNet training dataset

# this function resembles the Square-Region Bottom-up Attention in Unified Transformer for image captioning
def SRBU_resize(img):
    width, height = img.size
# get the x_min, y_min, x_max, y_max coordinates of the image
    x_min, y_min, x_max, y_max = 0, 0, width, height
    size = max(width, height)
    x_center = (x_min + x_max) // 2
    y_center = (y_min + y_max) // 2
    x_min = x_center - size // 2
    y_min = y_center - size // 2
    x_max = x_center + size // 2
    y_max = y_center + size // 2
    if x_min < 0:
        x_min = 0
    if y_min < 0:
        y_min = 0
    if x_max > img.size[0]:
        x_min = x_min - (x_max - img.size[0])
        x_max = img.size[0]
    if y_max > img.size[1]:
        y_min = y_min - (y_max - img.size[1])
        y_max = img.size[1]
    return transforms.functional.crop(img, x_min, y_min, x_max, y_max)

# transform for training vit on imagenet dataset
def create_transforms():
    train_transform = transforms.Compose([
        transforms.Lambda(SRBU_resize),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.2),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # Mean of ImageNet training set
            std=[0.229, 0.224, 0.225]  # Standard deviation of ImageNet training set
        )
    ])
    return train_transform

def save_checkpoint(model, optimizer, epoch, lr, checkpoint_path, base_val_acc):
    state = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'lr': lr,
        'base_val_acc': base_val_acc
    }
    torch.save(state, checkpoint_path)

def load_checkpoint(model, optimizer, checkpoint_path):
    state = torch.load(checkpoint_path)
    model.load_state_dict(state['model_state_dict'])
    optimizer.load_state_dict(state['optimizer_state_dict'])
    epoch = state['epoch']
    lr = state['lr']
    base_val_acc = state['base_val_acc']
    return model, optimizer, epoch, lr, base_val_acc

# Load the ImageNet dataset
def load_imagenet_data(data_dir, batch_size):
    train_transform = create_transforms()
    train_dataset = ImageFolder(data_dir, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return train_loader

# Training loop
def train(model, train_loader, criterion, optimizer, num_epochs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()

    for epoch in range(num_epochs):
        train_loss_meter = AverageMeter()
        top1_accuracy_meter = AverageMeter()

        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update meters
            acc1 = accuracy(outputs, labels, topk=(1,))
            train_loss_meter.update(loss.item(), images.size(0))
            top1_accuracy_meter.update(acc1[0].item(), images.size(0))

        print(f'Train Epoch [{epoch + 1}/{num_epochs}] Loss: {train_loss_meter.avg:.4f} '
              f'Top-1 Accuracy: {top1_accuracy_meter.avg:.2f}%')

# defining learning rate decay function
def lr_decay(epoch):
    if epoch < 3:
        return 10
    elif epoch < 6:
        return 1
    elif epoch < 10:
        return 0.8
    elif epoch >= 10:
        return 0.1
    
# Main function to train a ViT model on ImageNet
def main(rank, args):
    train(model, train_loader, criterion, optimizer, num_epochs)

    # initialize process group
    dist.init_process_group(backend="nccl", init_method="env://", world_size=args.world_size, rank=rank)
    print("=> Distributed Agent Rank {}: Started training.".format(rank))
    # load dataset
    if not args.test_mode:
        train_loader = load_imagenet_data(args.train_dir, batch_size)
        val_loader = load_imagenet_data(args.val_dir, batch_size)    
    elif args.test_mode:
        test_loader = load_imagenet_data(args.test_dir, batch_size)

    # setting device for using multiple GPUs
    device = torch.device("cuda:{}".format(rank))
    # setting number of GPUs
    torch.cuda.set_device(device)
    # Define Model ##############################################################
    # Specify the ViT model architecture class
    if not args.use_unified_vit:
        model_class = vit_models.vit_base_patch16_224
    elif args.use_unified_vit:
        model_class = uvit_models.unified_vit_base_patch16_224
    # Create model config
    model = model_class(Pretrained=False, num_classes=args.num_cls)
    model.to(device)
    model = DDP(model, device_ids=[rank], output_device=rank)

    load_epoch = 0
    base_val_acc = 0.0

    # define loss function
    criterion = nn.CrossEntropyLoss()
    # define optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_decay)
    # if the path exists, load the model from the checkpoint (Loading Model if exists)
    if os.path.exists(f"{args.checkpoint_path}/swin-t_continue.pth") and args.continue_training and rank == 0:
        model, optimizer, load_epoch, args.learning_rate, base_val_acc = load_checkpoint(model, optimizer, f"{args.checkpoint_path}/swin-t_continue.pth")
        print(f"Loaded model from checkpoint at epoch {load_epoch+1} with learning rate {args.learning_rate} and base validation accuracy {base_val_acc}.")
        load_epoch += 1
    
    dist.barrier()
    
    # start training process
    if not args.test_mode:

        prev_val_acc = None
        prev_val_loss = None
        updated = False
        ###########################################################################
        #Begin Training Loop
        ###########################################################################
        for epoch in range(load_epoch, args.num_epochs):
            dist.barrier()
            # of len(args.active_data_cases) is 0, then the training is done
            if len(args.active_data_cases) == 0:
                print(f"Training is done. Validation loss is not improving anymore with a threshold of {args.val_loss_threshold}")
                break
            train_loss = []
            train_acc = []
            val_loss = []
            val_acc = []
            for idx, data_case in enumerate(args.active_data_cases):
                args.data_case = data_case
                # print data_case in upper case
                print(f"Rank: {rank} | Epoch: {epoch}")
                print(f"Rank: {rank} | Learning Rate: {optimizer.param_groups[-1]['lr']:.6f}")
                print(f"Rank: {rank} | Data Case: {data_case.upper()}")
                #train_loader, val_loader = load_loaders(args, df_train, df_val, None)
                if args.shuffle:
                    train_loaders[idx].sampler.set_epoch(epoch)
                # train model
                train_loss_data_case, train_acc_data_case = train_model(model, train_loaders[idx], criterion, optimizer, epoch, device, args)
                dist.barrier()
                # validate model
                val_loss_data_case, val_acc_data_case = val_model(model, val_loaders[idx], criterion, epoch, device, args)
                dist.barrier()
                print(f"Epoch: {epoch} | Data Case: {data_case.upper()} | Train Loss: {train_loss_data_case:.4f} | Train Acc: {train_acc_data_case:.4f} | Val Loss: {val_loss_data_case:.4f} | Val Acc: {val_acc_data_case:.4f}")
                print("------------------------------------------------------------------------------------------------------------------")
                train_loss.append(train_loss_data_case)
                train_acc.append(train_acc_data_case)
                val_loss.append(val_loss_data_case)
                val_acc.append(val_acc_data_case)
                #saving the training and validation loss and accuracy
                if args.save_loss_acc:
                    np.save(f"{args.loss_acc_folder}/{args.data_case}/train_loss_epoch_{epoch}_rank_{rank}.npy", np.array(train_loss_data_case))
                    np.save(f"{args.loss_acc_folder}/{args.data_case}/train_acc_epoch_{epoch}_rank_{rank}.npy", np.array(train_acc_data_case))
                    np.save(f"{args.loss_acc_folder}/{args.data_case}/val_loss_epoch_{epoch}_rank_{rank}.npy", np.array(val_loss_data_case))
                    np.save(f"{args.loss_acc_folder}/{args.data_case}/val_acc_epoch_{epoch}_rank_{rank}.npy", np.array(val_acc_data_case))
            # update learning rate
            dist.barrier()
            scheduler.step()
            # update the structure of prev_val_acc if a datacase is removed
            if prev_val_acc is None or updated:
                prev_val_acc = val_acc
                prev_val_loss = val_loss
                updated = False
            # update prev_val_acc if validation accuracy is increasing
            for idx in range(len(prev_val_acc)):
                if val_acc[idx] > prev_val_acc[idx]:
                    prev_val_acc[idx] = val_acc[idx]
                if val_loss[idx] < prev_val_loss[idx]:
                    prev_val_loss[idx] = val_loss[idx]

            epoch_train_loss_mean = np.mean(train_loss)
            epoch_train_acc_mean = np.mean(train_acc)
            epoch_val_loss_mean = np.mean(val_loss)
            epoch_val_acc_mean = np.mean(val_acc)

            epoch_val_loss_std = np.std(val_loss)
            epoch_val_acc_std = np.std(val_acc)
            epoch_train_loss_std = np.std(train_loss)
            epoch_train_acc_std = np.std(train_acc)

            print(f"Rank: {rank} | Epoch: {epoch} | Train Loss STDV: {epoch_train_loss_std:.4f} | Train Loss Mean: {epoch_train_loss_mean:.4f} | Train Acc STDV: {epoch_train_acc_std:.4f} | Train Acc Mean: {epoch_train_acc_mean:.4f}")
            print(f"Rank: {rank} | Epoch: {epoch} | Val Loss STDV: {epoch_val_loss_std:.4f} | Val Loss Mean: {epoch_val_loss_mean:.4f} | Val Acc STDV: {epoch_val_acc_std:.4f} | Val Acc Mean: {epoch_val_acc_mean:.4f}")

            #saving the best model
            dist.barrier()
            if float(f"{epoch_val_acc_mean:.4f}") > base_val_acc and rank==0:
                print(f"Best Model Mean Val Accuracy: {base_val_acc:.4f}")
                base_val_acc = float(f"{epoch_val_acc_mean:.4f}")
                print(f"New Best Model Mean Val Accuracy: {base_val_acc:.4f}")

                save_checkpoint(model, optimizer, epoch, args.learning_rate, f"{args.checkpoint_path}/swin-t_best.pth", base_val_acc)
                print("New Best Model saved.")
                best_found = True
            else:
                best_found = False
            if rank == 0:
                save_checkpoint(model, optimizer, epoch, args.learning_rate, f"{args.checkpoint_path}/swin-t_continue.pth", base_val_acc)
                print("Model saved.")
            dist.barrier()
            # stop model training on datacase if validation accuracy is not increasing
            #dist.barrier()
            #if epoch > 0 and rank == 0:
            #    for idx in range(len(prev_val_acc)):
            #        if val_loss[idx] > prev_val_loss[idx] + args.val_loss_threshold and not best_found:
            #            print("*********************************")
            #            print("Early Stopping for Data Case: {}".format(args.active_data_cases[idx].upper()))
            #            print("*********************************")
            #            print(f"Validation loss for {args.active_data_cases[idx].upper()} is not increasing. Stopping training on {args.active_data_cases[idx].upper()}.")
            #            print(f"Previous validation loss: {prev_val_loss[idx]:.4f} | Current validation loss: {val_loss[idx]:.4f} is not less than Threshold: {prev_val_loss[idx] - args.val_loss_threshold:.4f}")
            #            del args.active_data_cases[idx]
            #            del train_loaders[idx]
            #            del val_loaders[idx]
            #            updated = True
            #            break
            print("------------------------------------------------------------------------------------------------------------------")
    
    if args.test_mode:
        #load model
        model, _, load_epoch, _, _ = load_checkpoint(model, optimizer, f"{args.checkpoint_path}/swin-t_best.pth")
        print("Best Model loaded.")
        total_test_loss = []
        total_test_acc = []
        for data_case in args.active_data_cases:
            args.data_case = data_case
            test_loader = load_loaders(args, None, None, df_test, rank)
            test_loss, test_acc = val_model(model, test_loader, criterion, load_epoch, device, args)
            print(f"For test-id {args.test_id} and data-case {args.data_case.upper()} | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
            print("------------------------------------------------------------------------------------------------------------------")
            dist.barrier()
            total_test_acc.append(test_acc)
            total_test_loss.append(test_loss)
            # save results
            if args.save_loss_acc:
                np.save(f"{args.loss_acc_folder}/{args.data_case}/test_loss_test_id_{args.test_id}.npy", np.array(total_test_loss))
                np.save(f"{args.loss_acc_folder}/{args.data_case}/test_acc_test_id_{args.test_id}.npy", np.array(total_test_acc))
                print(f"Loss and Accuracy for test saved in: {args.loss_acc_folder}/{args.data_case}/")
 
        # calculate the mean, std and median of the test loss and accuracy
        total_test_loss_mean = np.mean(total_test_loss)
        total_test_loss_std = np.std(total_test_loss)
        total_test_loss_median = np.median(total_test_loss)
        total_test_acc_mean = np.mean(total_test_acc)
        total_test_acc_std = np.std(total_test_acc)
        total_test_acc_median = np.median(total_test_acc)
        print(f"For test-id {args.test_id} | Test Loss Mean: {total_test_loss_mean:.4f} | Test Loss Std: {total_test_loss_std:.4f} | Test Loss Median: {total_test_loss_median:.4f} | Test Acc Mean: {total_test_acc_mean:.4f} | Test Acc Std: {total_test_acc_std:.4f} | Test Acc Median: {total_test_acc_median:.4f}")
        if args.save_loss_acc:
                path_test_loss = f"{args.loss_acc_folder}/total_test_loss_test_id_{args.test_id}.npy"
                np.save(path_test_loss, np.array(total_test_loss))
                path_test_acc = f"{args.loss_acc_folder}/total_test_acc_test_id_{args.test_id}.npy"
                np.save(path_test_acc, np.array(total_test_acc))
                print(f"Loss and Accuracy for test saved in:")
                print(path_test_loss)
                print(test_acc)

    dist.destroy_process_group()
                

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ViT and UViT and other Unified models.")
    parser.add_argument("--learning_rate", default=0.00002, type=float)
    parser.add_argument("--val_loss_threshold", default=0.01, type=float)
    parser.add_argument("--lr_decay", default=0.1, type=float, help="The multiplier by which the learning rate is reduced")

    parser.add_argument("--world_size", default="4", type=int, help="Number of subprocesses/GPUs to use")
    parser.add_argument("--num_epochs", default=25, type=int)
    parser.add_argument("--random_seed", default=1, type=int)
    parser.add_argument("--save_logits_every_n_ep", default=2, type=int)
    parser.add_argument("--batch_size", default=10, type=int, help="Batch size for each subprocess")
    parser.add_argument("--num_cls", default=1000, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--num_runs", default=1, type=int)
    parser.add_argument("--test_id", default=1, type=int)
    parser.add_argument("--port", default="8888", type=str)
    parser.add_argument("--continue_from_run", default=0, type=int, help="Continue from run number")

    parser.add_argument("--dataset", default="ILSVRC2017", type=str)
    parser.add_argument("--checkpoint_path", default="svo/swin_checkpoints", type=str)
    parser.add_argument("--data_folder", default="data", type=str, help="The folder where the images data is stored.")

    parser.add_argument("--continue_training", default=True, type=bool)
    parser.add_argument("--shuffle", default=True, type=bool)
    parser.add_argument("--save_logits", default=True, type=bool)
    parser.add_argument("--save_loss_acc", default=True, type=bool)
    parser.add_argument("--create_soups", default=False, type=bool)
    parser.add_argument("--test_mode", default=False, type=bool)
    parser.add_argument("--augmentation", default=False, type=bool)
    # inactive arguments used inside code only, changes wont be affected here
    parser.add_argument("--logits_folder", default="logits", type=str)
    parser.add_argument("--loss_acc_folder", default="loss_acc", type=str)
    parser.add_argument("--data_case", default="svo", type=str, help="this is for internal use in the code, change will not be reflected in the code.")
    # parse args
    args = parser.parse_args()
    
    if args.test_mode:
        args.active_data_cases = args.active_data_cases_test
    # set up environment
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = args.port
    continue_from_run = 0
    
    if args.continue_from_run > 0:
        continue_from_run = args.continue_from_run-1
        args.checkpoint_path = os.path.join(args.checkpoint_path, f"run_{continue_from_run+1}")
        
    for run in range(continue_from_run, args.num_runs):
        if run > 0:
            args.checkpoint_path = args.checkpoint_path[:-(len(f"run_{run+1}")+1)]

        # update paths according to run number
        args.checkpoint_path = os.path.join(args.checkpoint_path, f"run_{run+1}")
        args.logits_folder = os.path.join(args.checkpoint_path, args.logits_folder)
        args.loss_acc_folder = os.path.join(args.checkpoint_path, args.loss_acc_folder)

        print("------------------------------------------------------------------------------------------------------------------")
        print(f"Starting Run Iteration: ({run+1}/{args.num_runs})")
        print("Current Checkpoint Path: ", args.checkpoint_path)
        print("Current Dataset Version: ", args.train_cvs_ver)
        print("------------------------------------------------------------------------------------------------------------------")
        # prepare folders for saving run results and models
        if not os.path.exists(args.checkpoint_path):
            os.makedirs(args.checkpoint_path)
        # if logits folder does not exist, create it
        if not os.path.exists(args.logits_folder):
            os.makedirs(args.logits_folder)
        # if loss_acc folder does not exist, create it
        if not os.path.exists(args.loss_acc_folder):
            os.makedirs(args.loss_acc_folder)
        # create data case folders in logits folder for train
        if not args.test_mode:
            if not os.path.exists(f"{args.logits_folder}/{data_case}"):
                os.makedirs(f"{args.logits_folder}/{data_case}")
            if not os.path.exists(f"{args.loss_acc_folder}/{data_case}"):
                os.makedirs(f"{args.loss_acc_folder}/{data_case}")
        # create data case folders in logits folder for test       
        if args.test_mode:             
            if not os.path.exists(f"{args.logits_folder}/{data_case}"):
                os.makedirs(f"{args.logits_folder}/{data_case}")
            if not os.path.exists(f"{args.loss_acc_folder}/{data_case}"):
                os.makedirs(f"{args.loss_acc_folder}/{data_case}")
        ###########################################################
        # Start Run
        ###########################################################
        # set random seed
        torch.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)
        np.random.seed(args.random_seed)
        # set number of subprocesses
        mp.spawn(main, nprocs=args.world_size, args=(args,), join=True)
        # shutdown subprocesses
        args.logits_folder = "logits"
        args.loss_acc_folder = "loss_acc"
        print(f"Finished run {run+1}/{args.num_runs}.")
        print("------------------------------------------------------------------------------------------------------------------")