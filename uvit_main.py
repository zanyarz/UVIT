import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from timm.utils import AverageMeter, accuracy

import os
import argparse
import numpy as np

from uvit_utils import display_models
from uvit_trainer import Unified_Trainer

# main function
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ViT and UViT and other Unified models.")
    parser.add_argument("--model_name", default="Unified_ViT", type=str, help="Choose while running the code and in program.")
    parser.add_argument("--resolution", default=224, type=int, help="224 or 384 for ViT models")
    parser.add_argument("--dataset", default="ImageNet-1k", type=str, help="for ImageNet-21k change to ImageNet-21k and --use_custom_dataset")
    parser.add_argument("--split", default="train", type=str, help="train, val or test")
    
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
    parser.add_argument("--use_custom_dataset", action="store_true", default=False, help="Use custom dataset or not.")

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
    print("        DR.ZZ & DR.TB        ")
    print("      # # # # # # # # #      ")
    print("    MATMUL-SOFTMAX-MATMUL    ")
    print("       # Uified-Magic #      ")
    print("          # # # # #          ")
    print("             UCCS            ")
    print("             ####            ")
    print("       October,6th,2023      ")
    print("    The Magician From Pars   ")
    print("   For Shahin Borzouei Ph.D. ")
    print("------------------------------------------------------------------------------------------------------------------")
    # printing a giant arrow from left to right

    show = input("After this statement you are asked to enter your model name for training. You can display the models by typing 'yes' or 'y' and press enter to continue.")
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
    input("Press enter to start the training process...")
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
        # define ViT_Trainer class object
        U_ViT = Unified_Trainer(args)
        # start training
        mp.spawn(U_ViT.main, nprocs=args.world_size, args=(args,), join=True)
        # shutdown subprocesses
        args.logits_folder = "logits"
        args.loss_acc_folder = "loss_acc"
        print(f"Finished run {run+1}/{args.num_runs}.")
        print("------------------------------------------------------------------------------------------------------------------")