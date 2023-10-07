# this is a code for training timm.models.vit_base_patch16_224 on imagenet dataset
# the path to dataset is: /imagenet/train and /imagenet/val

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from timm.utils import AverageMeter, accuracy

import os
import argparse
import numpy as np

from uvit_utils import save_checkpoint, load_checkpoint, load_imagenet_data, set_optimizer, set_scheduler, set_loss, set_model, display_models


# Training loop
def train_model(model, train_loader, criterion, optimizer, epoch, device, rank, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()

    train_loss_meter = AverageMeter()
    top1_accuracy_meter = AverageMeter()

    for batch_idx, (images, labels) in enumerate(train_loader):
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
        if batch_idx % 10 == 0:
            print(f"Rank: {rank} | Epoch: {epoch} | Batch: {batch_idx} | Train Loss: {train_loss_meter.avg:.4f} | Train Acc: {top1_accuracy_meter.avg:.4f}")
    return train_loss_meter.avg, top1_accuracy_meter.avg

def val_model(model, val_loader, criterion, epoch, device, rank, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    val_loss_meter = AverageMeter()
    top1_accuracy_meter = AverageMeter()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(val_loader):
            images, labels = images.to(device), labels.to(device)
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Update meters
            acc1 = accuracy(outputs, labels, topk=(1,))
            val_loss_meter.update(loss.item(), images.size(0))
            top1_accuracy_meter.update(acc1[0].item(), images.size(0))
            if batch_idx % 10 == 0:
                print(f"Rank: {rank} | Epoch: {epoch} | Batch: {batch_idx} | Val Loss: {val_loss_meter.avg:.4f} | Val Acc: {top1_accuracy_meter.avg:.4f}")
    return val_loss_meter.avg, top1_accuracy_meter.avg

# Main function to train a ViT model on ImageNet
def main(rank, args):
    # initialize process group
    dist.init_process_group(backend="nccl", init_method="env://", world_size=args.world_size, rank=rank)
    print("=> Distributed Agent Rank {}: Started training.".format(rank))
    # setting device for using multiple GPUs
    device = torch.device("cuda:{}".format(rank))
    # setting number of GPUs
    torch.cuda.set_device(device)

    #to do : add more variations for models
    # Specify the ViT model architecture class and set resolution respectively
    model_class, args = set_model(args)
    # load dataset
    if not args.test_mode:
        train_loader = load_imagenet_data(args.train_dir, args.batch_size, args)
        val_loader = load_imagenet_data(args.val_dir, args.batch_size, args)
    elif args.test_mode:
        test_loader = load_imagenet_data(args.test_dir, args.batch_size, args)

    # Define Model ##############################################################
    model = model_class(Pretrained=False, num_classes=args.num_cls)
    model.to(device)
    model = DDP(model, device_ids=[rank], output_device=rank)

    load_epoch = 0
    base_val_acc = 0.0

     # define optimizer and scheduler and loss function
    criterion = set_loss(args)
    optimizer = set_optimizer(model, args)
    scheduler = set_scheduler(optimizer, args)

    # if the path exists, load the model from the checkpoint (Loading Model if exists)
    if os.path.exists(f"{args.checkpoint_path}/{args.model_name}_continue.pth") and args.continue_training and rank == 0:
        model, optimizer, load_epoch, args.learning_rate, base_val_acc = load_checkpoint(model, optimizer, f"{args.checkpoint_path}/{args.model_name}_continue.pth")
        print(f"Loaded model from checkpoint at epoch {load_epoch+1} with learning rate {args.learning_rate} and base validation accuracy {base_val_acc}.")
        load_epoch += 1

    dist.barrier()

    # start training process
    if not args.test_mode:
        # Early Stopping Utility
        if args.early_stopping:
            prev_val_acc = None
            prev_val_loss = None
            updated = False
        ###########################################################################
        #Begin Training Loop
        ###########################################################################
        for epoch in range(load_epoch, args.num_epochs):
            dist.barrier()
            # print data_case in upper case
            print(f"Rank: {rank} | Epoch: {epoch}")
            print(f"Rank: {rank} | Learning Rate: {optimizer.param_groups[-1]['lr']:.6f}")

            if args.shuffle:
                train_loader.sampler.set_epoch(epoch)
            # train model
            train_loss, train_acc = train_model(model, train_loader, criterion, optimizer, epoch, device, args)
            dist.barrier()
            # validate model
            val_loss, val_acc = val_model(model, val_loader, criterion, epoch, device, args)
            dist.barrier()
            print(f"Rank: {rank} | Epoch: {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            print("------------------------------------------------------------------------------------------------------------------")
            #saving the training and validation loss and accuracy
            if args.save_loss_acc and rank == 0:
                np.save(f"{args.loss_acc_folder}/train_loss_epoch_{epoch}_rank_{rank}.npy", np.array(train_loss))
                np.save(f"{args.loss_acc_folder}/train_acc_epoch_{epoch}_rank_{rank}.npy", np.array(train_acc))
                np.save(f"{args.loss_acc_folder}/val_loss_epoch_{epoch}_rank_{rank}.npy", np.array(val_loss))
                np.save(f"{args.loss_acc_folder}/val_acc_epoch_{epoch}_rank_{rank}.npy", np.array(val_acc))
            # update learning rate
            dist.barrier()
            scheduler.step()
            
            # Early Stopping Utility
            ## update the structure of prev_val_acc if a datacase is removed
            if args.early_stopping and (prev_val_acc is None or updated):
                prev_val_acc = val_acc
                prev_val_loss = val_loss
                updated = False
            ## update prev_val_acc if validation accuracy is increasing
            if args.early_stopping and val_acc > prev_val_acc:
                prev_val_acc = val_acc
            if args.early_stopping and val_loss < prev_val_loss:
                prev_val_loss = val_loss
            
            #saving the best model 
            dist.barrier()
            if float(f"{val_acc:.4f}") > base_val_acc and rank==0:
                print(f"Best Model Mean Val Accuracy: {base_val_acc:.4f}")
                base_val_acc = float(f"{val_acc:.4f}")
                print(f"New Best Model Mean Val Accuracy: {base_val_acc:.4f}")
                save_checkpoint(model, optimizer, epoch, args.learning_rate, f"{args.checkpoint_path}/{args.model_name}.pth", base_val_acc)
                print("New Best Model saved.")
                best_found = True
            else:
                best_found = False
            if rank == 0:
                save_checkpoint(model, optimizer, epoch, args.learning_rate, f"{args.checkpoint_path}/{args.model_name}.pth", base_val_acc)
                print("Model saved.")
            dist.barrier()
            # stop model training on datacase if validation accuracy is not increasing
            #dist.barrier()
            if args.early_stoping and epoch > 0 and rank == 0:
                if args.early_stoping and val_loss > prev_val_loss + args.val_loss_threshold and not best_found:
                        print("*********************************")
                        print("Early Stopping for Model: {}".format(args.model_name.upper()))
                        print("*********************************")
                        print(f"Validation loss is not increasing. Stopping training...")
                        print(f"Previous validation loss: {prev_val_loss:.4f} | Current validation loss: {val_loss:.4f} is not less than Threshold: {prev_val_loss - args.val_loss_threshold:.4f}")
                        updated = True
                        break
            print("------------------------------------------------------------------------------------------------------------------")

    if args.test_mode:
        #load model
        model, _, load_epoch, _, _ = load_checkpoint(model, optimizer, f"{args.checkpoint_path}/{args.model_name}.pth")
        print("Best Model loaded.")
        test_loader = load_imagenet_data(args.test_dir, args.batch_size)
        test_loss, test_acc = val_model(model, test_loader, criterion, load_epoch, device, args)
        print(f"Test-Set Results ==> Test Loss Avg: {test_loss:.4f} | Test Acc Avg: {test_acc:.4f}")
        print("------------------------------------------------------------------------------------------------------------------")
        dist.barrier()

        if args.save_loss_acc and rank == 0:
            np.save(f"{args.loss_acc_folder}/test_loss.npy", np.array(test_loss))
            np.save(f"{args.loss_acc_folder}/test_acc_test.npy", np.array(test_acc))
            print(f"Loss and Accuracy for test saved in: {args.loss_acc_folder}/")
            print("------------------------------------------------------------------------------------------------------------------") 
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ViT and UViT and other Unified models.")
    parser.add_argument("--model_name", default="Unified_ViT", type=str, help="Choose while running the code and in program.")
    parser.add_argument("--resolution", default=224, type=int, help="224 or 384 for ViT models")
    parser.add_argument("--dataset", default="ILSVRC2017", type=str)
    
    parser.add_argument("--learning_rate", default=0.0001, type=float)
    parser.add_argument("--lr_decay", default=0.1, type=float, help="The multiplier by which the learning rate is reduced")
    parser.add_argument("--weight_decay", default=0.0001, type=float, help="The weight decay parameter for the optimizer")
    parser.add_argument("--momentum", default=0.9, type=float, help="only used for SGD optimizer")
    parser.add_argument("--optimizer", default="Adam", type=str, help="The optimizer to use for training.")
    parser.add_argument("--scheduler", default="CosineAnnealingLR", type=str, help="The scheduler to use for training.")
    parser.add_argument("--loss_function", default="CrossEntropyLoss", type=str, help="The loss function to use for training.")
    parser.add_argument("--val_loss_threshold", default=0.01, type=float)

    parser.add_argument("--world_size", default="4", type=int, help="Number of subprocesses/GPUs to use")
    parser.add_argument("--num_epochs", default=50, type=int)
    parser.add_argument("--random_seed", default=7, type=int)
    parser.add_argument("--batch_size", default=100, type=int, help="Batch size for each subprocess")
    parser.add_argument("--num_cls", default=1000, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--num_runs", default=1, type=int)
    parser.add_argument("--port", default="8888", type=str)
    parser.add_argument("--continue_from_run", default=0, type=int, help="Continue from run number")

    parser.add_argument("--checkpoint_path", default="", type=str)
    parser.add_argument("--train_dir", default="data/imagenet/train", type=str, help="The folder where the images data is stored.")
    parser.add_argument("--val_dir", default="data/imagenet/val", type=str, help="The folder where the images data is stored.")
    parser.add_argument("--test_dir", default="data/imagenet/test", type=str, help="The folder where the images data is stored.")

    parser.add_argument("--early_stopping", action="store_true", default=False, help="Early stopping for training.")
    parser.add_argument("--continue_training", action="store_true", default=False, help="Continue training from checkpoint.")
    parser.add_argument("--shuffle", default=True, type=bool, help="Shuffle the dataset before training. Set to false here for disabling shuffling.")
    parser.add_argument("--save_loss_acc", action="store_true", default=False, help="Save loss and accuracy for each epoch.")
    parser.add_argument("--test_mode", action="store_true", default=False, help="Test mode for testing the model on test set.")

    # inactive arguments used inside code only, changes wont be affected here
    parser.add_argument("--logits_folder", default="logits", type=str)
    parser.add_argument("--loss_acc_folder", default="loss_acc", type=str)

    # parse args
    args = parser.parse_args()

    # set up environment
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = args.port
    continue_from_run = 0
    print("------------------------------------------------------------------------------------------------------------------")
    print("This code is for training Unified Vision Transformer (UViT) and other unified models as well as original models for fair comparison.")
    print("Licensed under NC-BY-4.0. Copyright 2023. Dr. Zanyar Zohourianshahzadi Ph.D. and Dr. Terrance Edward Boult. Ph.D. (Tenure Professor).")
    print("The world will never be the same after this code. For Shain Borzouei Ph.D! my hero mom who passed away after fighting metastatic breast cancer for 2 years and 7 months. She was not only the best friend and mentor i had all my life, but my best friend and forever love. I will always love you mom.")
    print("------------------------------------------------------------------------------------------------------------------")
    # ask for yes or no to dispplay models
    # with multiple prints make a graphical figure that represents a big number 1
    print("------------------------------------------------------------------------------------------------------------------")
    print("              #              ")
    print("            # # #            ")
    print("          # # # # #          ")
    print("        DR.ZZ & DR.TB        ")          ")
    print("      # # # # # # # # #      ")
    print("    MATMUL-SOFTMAX-MATMUL    ")
    print("       # Uified-Magic #      ")
    print("          # # # # #          ")
    print("             UCCS            ")
    print("             ####            ")
    print("       October,6th,2023      ")
    print("    The Magician From Pars   ")
    print("   For Shain Borzouei Ph.D.  ")
    print("------------------------------------------------------------------------------------------------------------------")
    # printing a giant arrow from left to right

    show = input("After this statement you are asked to enter your model name for training. You can display the models by typing 'yes' or 'y' and press enter to continue. Otherwise just press any key to continue and then enter your model name.")
    if show.lower() == "yes" or show.lower() == "y":
        display_models()
    args.model_name = input("Enter your model name for training ==> ")

    show_args = input("You can display the arguments by typing 'yes' or 'y' and press enter to continue.")
    if show_args.lower() == "yes" or show_args.lower() == "y":
        print(args)
    # set checkpoint path
    args.checkpoint_path = os.path.join(args.checkpoint_path, args.model_name)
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
        print("Current Dataset Version: ", args.dataset)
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
        ###########################################################
        # Start Run
        ###########################################################
        # set random seed nm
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
