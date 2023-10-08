# this is a code for training timm.models.vit_base_patch16_224 on imagenet dataset
# the path to dataset is: /imagenet/train and /imagenet/val

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from timm.utils import AverageMeter, accuracy

import os
import numpy as np

from uvit_utils import save_checkpoint, load_checkpoint, load_imagenet_data, set_optimizer, set_scheduler, set_loss, set_model, display_models

class Unified_Trainer:
    # Constructor
    def __init__(self, args):
        self.args = args

    # Training loop
    def train_model(self, model, train_loader, criterion, optimizer, epoch, device, rank, args):
        args.split = "train"
        self.args = args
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

    def val_model(self, model, val_loader, criterion, epoch, device, rank, args):
        args.split = "val"
        self.args = args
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
    def main(self, rank, args):
        # initialize process group
        self.args = args
        dist.init_process_group(backend="nccl", init_method="env://", world_size=self.args.world_size, rank=rank)
        print("=> Distributed Agent Rank {}: Started training.".format(rank))
        # setting device for using multiple GPUs
        device = torch.device("cuda:{}".format(rank))
        # setting number of GPUs
        torch.cuda.set_device(device)

        #to do : add more variations for models
        # Specify the ViT model architecture class and set resolution respectively
        model_class, self.args = set_model(self.args)
        # load dataset
        if not self.args.test_mode:
            train_loader = load_imagenet_data(self.args.train_dir, rank, self.args)
            val_loader = load_imagenet_data(self.args.val_dir, rank, self.args)
        elif self.args.test_mode:
            test_loader = load_imagenet_data(self.args.test_dir, rank, self.args)

        # Define Model ##############################################################
        model = model_class(pretrained=False, num_classes=self.args.num_cls)
        model.to(device)
        model = DDP(model, device_ids=[rank], output_device=rank)

        load_epoch = 0
        base_val_acc = 0.0

        # define optimizer and scheduler and loss function
        criterion = set_loss(self.args)
        optimizer = set_optimizer(model, self.args)
        scheduler = set_scheduler(optimizer, self.args)

        # if the path exists, load the model from the checkpoint (Loading Model if exists)
        if os.path.exists(f"{self.args.checkpoint_path}/{self.args.model_name}_continue.pth") and self.args.continue_training and rank == 0:
            model, optimizer, load_epoch, self.args.learning_rate, base_val_acc = load_checkpoint(model, optimizer, f"{self.args.checkpoint_path}/{self.args.model_name}_continue.pth")
            print(f"Loaded model from checkpoint at epoch {load_epoch+1} with learning rate {self.args.learning_rate} and base validation accuracy {base_val_acc}.")
            load_epoch += 1

        dist.barrier()

        # start training process
        if not self.args.test_mode:
            # Early Stopping Utility
            if self.args.early_stopping:
                prev_val_acc = None
                prev_val_loss = None
                updated = False
            ###########################################################################
            #Begin Training Loop
            ###########################################################################
            for epoch in range(load_epoch, self.args.num_epochs):
                dist.barrier()
                # print data_case in upper case
                print(f"Rank: {rank} | Epoch: {epoch}")
                print(f"Rank: {rank} | Learning Rate: {optimizer.param_groups[-1]['lr']:.6f}")

                if self.args.shuffle:
                    train_loader.sampler.set_epoch(epoch)
                # train model
                train_loss, train_acc = self.train_model(model, train_loader, criterion, optimizer, epoch, device, rank, self.args)
                dist.barrier()
                # validate model
                val_loss, val_acc = self.val_model(model, val_loader, criterion, epoch, device, self.args)
                dist.barrier()
                print(f"Rank: {rank} | Epoch: {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
                print("------------------------------------------------------------------------------------------------------------------")
                #saving the training and validation loss and accuracy
                if self.args.save_loss_acc and rank == 0:
                    np.save(f"{self.args.loss_acc_folder}/train_loss_epoch_{epoch}_rank_{rank}.npy", np.array(train_loss))
                    np.save(f"{self.args.loss_acc_folder}/train_acc_epoch_{epoch}_rank_{rank}.npy", np.array(train_acc))
                    np.save(f"{self.args.loss_acc_folder}/val_loss_epoch_{epoch}_rank_{rank}.npy", np.array(val_loss))
                    np.save(f"{self.args.loss_acc_folder}/val_acc_epoch_{epoch}_rank_{rank}.npy", np.array(val_acc))
                # update learning rate
                dist.barrier()
                scheduler.step()
            
                # Early Stopping Utility
                ## update the structure of prev_val_acc if a datacase is removed
                if self.args.early_stopping and (prev_val_acc is None or updated):
                    prev_val_acc = val_acc
                    prev_val_loss = val_loss
                    updated = False
                ## update prev_val_acc if validation accuracy is increasing
                if self.args.early_stopping and val_acc > prev_val_acc:
                    prev_val_acc = val_acc
                if self.args.early_stopping and val_loss < prev_val_loss:
                    prev_val_loss = val_loss
            
                #saving the best model 
                dist.barrier()
                if float(f"{val_acc:.4f}") > base_val_acc and rank==0:
                    print(f"Best Model Mean Val Accuracy: {base_val_acc:.4f}")
                    base_val_acc = float(f"{val_acc:.4f}")
                    print(f"New Best Model Mean Val Accuracy: {base_val_acc:.4f}")
                    save_checkpoint(model, optimizer, epoch, self.args.learning_rate, f"{self.args.checkpoint_path}/{self.args.model_name}.pth", base_val_acc)
                    print("New Best Model saved.")
                    best_found = True
                else:
                    best_found = False
                if rank == 0:
                    save_checkpoint(model, optimizer, epoch, self.args.learning_rate, f"{self.args.checkpoint_path}/{self.args.model_name}.pth", base_val_acc)
                    print("Model saved.")
                dist.barrier()
                # stop model training on datacase if validation accuracy is not increasing
                #dist.barrier()
                if self.args.early_stoping and epoch > 0 and rank == 0:
                    if self.args.early_stoping and val_loss > prev_val_loss + self.args.val_loss_threshold and not best_found:
                            print("*********************************")
                            print("Early Stopping for Model: {}".format(self.args.model_name.upper()))
                            print("*********************************")
                            print(f"Validation loss is not increasing. Stopping training...")
                            print(f"Previous validation loss: {prev_val_loss:.4f} | Current validation loss: {val_loss:.4f} is not less than Threshold:     {prev_val_loss - self.args.val_loss_threshold:.4f}")
                            updated = True
                            break
                print("------------------------------------------------------------------------------------------------------------------")

        if self.args.test_mode:
            #load model
            model, _, load_epoch, _, _ = load_checkpoint(model, optimizer, f"{self.args.checkpoint_path}/{self.args.model_name}.pth")
            print("Best Model loaded.")
            test_loader = load_imagenet_data(self.args.test_dir, rank, self.args)
            test_loss, test_acc = val_model(model, test_loader, criterion, load_epoch, device, self.args)
            print(f"Test-Set Results ==> Test Loss Avg: {test_loss:.4f} | Test Acc Avg: {test_acc:.4f}")
            print("------------------------------------------------------------------------------------------------------------------")
            dist.barrier()

            if self.args.save_loss_acc and rank == 0:
                np.save(f"{self.args.loss_acc_folder}/test_loss.npy", np.array(test_loss))
                np.save(f"{self.args.loss_acc_folder}/test_acc_test.npy", np.array(test_acc))
                print(f"Loss and Accuracy for test saved in: {self.args.loss_acc_folder}/")
                print("------------------------------------------------------------------------------------------------------------------") 
        dist.destroy_process_group()