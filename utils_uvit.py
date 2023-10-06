import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

#HACK THE ORDER: make sure the copying hack command is run to copy unified modules to timm models
import timm.models.vision_transformer as vit_models
import timm.models.vision_transformer_sam as vit_sam_models
import timm.models.vision_transformer_hybrid as vit_hybrid_models

import timm.models.unified_vision_transformer as uvit_models
import timm.models.unified_vision_transformer_hybrid as uvit_hybrid_models
import timm.models.unified_vision_transformer_sam as uvit_sam_models
import timm.models.unified_vision_transformer_v2_semi_unified as uvit_semi_unified_models

import timm.models.swin_transformer as swin_models
import timm.models.swin_transformer_v2 as swin_v2_models

import timm.models.unified_swin_transformer as uswin_models
import timm.models.unified_swin_transformer_v2 as uswin_v2_models
import timm.models.unified_swin_transformer_semi_unified as uswin_semi_unified_models
import timm.models.unified_swin_transformer_v2_semi_unified as uswin_v2_semi_unified_models

# this function resembles the Square-Region Bottom-up Attention in Unified Transformer for image captioning
def SRBU_resize(img):
    width, height = img.size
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
def create_transforms(args):
    train_transform = transforms.Compose([
        transforms.Lambda(SRBU_resize),
        transforms.Resize((args.resolution, args.resolution)),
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

# defining learning rate decay function
def lr_decay(epoch):
    if epoch < 3:
        return 10
    elif epoch < 6:
        return 1
    elif epoch < 20:
        return 0.8
    elif epoch >= 20:
        return 0.1

def set_loss(args):
    if args.loss_function == 'CrossEntropyLoss':
        criterion = nn.CrossEntropyLoss()
    elif args.loss_function == 'NLLLoss':
        criterion = nn.NLLLoss()
    elif args.loss_function == 'MSELoss':
        criterion = nn.MSELoss()
    elif args.loss_function == 'BCELoss':
        criterion = nn.BCELoss()
    elif args.loss_function == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss()
    elif args.loss_function == 'CTCLoss':
        criterion = nn.CTCLoss()
    elif args.loss_function == 'KLDivLoss':
        criterion = nn.KLDivLoss()
    elif args.loss_function == 'L1Loss':
        criterion = nn.L1Loss()
    return criterion
    
def set_scheduler(optimizer, args):
    if args.schduler == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=args.lr_decay)
    elif args.schduler == "MultiStepLR":
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3, 6, 10, 15, 18, 21, 24, 27, 30], gamma=args.lr_decay)
    elif args.schduler == "ExponentialLR":
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_decay)
    elif args.schduler == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0)
    elif args.schduler == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)
    elif args.scheduler =="Custom":
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_decay)
    return scheduler

def set_optimizer(model, args):
    if args.optimizer == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimizer == "RMSprop":
        optimizer = optim.RMSprop(model.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimzer == "Adadelta":
        optimizer = optim.Adadelta(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "Adagrad":
        optimizer = optim.Adagrad(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "SparseAdam":
        optimizer = optim.SparseAdam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "Adamax":
        optimizer = optim.Adamax(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "ASGD":
        optimizer = optim.ASGD(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "LBFGS":
        optimizer = optim.LBFGS(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "Rprop":
        optimizer = optim.Rprop(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "AdamP":
        optimizer = optim.AdamP(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    return optimizer

# Load the ImageNet dataset
def load_imagenet_data(data_dir, batch_size, args):
    train_transform = create_transforms(args)
    train_dataset = ImageFolder(data_dir, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return train_loader


def display_models():
    input("Showing All ViT Variants Ready for Training. Press Enter to continue...")
    print("ViT-Tiny-16-224")
    print("ViT-Tiny-16-384")
    print("ViT-Small-16-224")
    print("ViT-Small-16-384")
    print("ViT-Base-16-224")
    print("ViT-Base-16-384")
    print("ViT-Large-16-224")
    print("ViT-Large-16-384")
    print("ViT-Huge-16-224")
    print("ViT-Huge-16-384")
    input("Showing All UViT Variants Ready for Training. Press Enter to continue...")
    print("UViT-Tiny-16-224")
    print("UViT-Tiny-16-384")
    print("UViT-Small-16-224")
    print("UViT-Small-16-384")
    print("UViT-Base-16-224")
    print("UViT-Base-16-384")
    print("UViT-Large-16-224")
    print("UViT-Large-16-384")
    print("UViT-Huge-16-224")
    print("UViT-Huge-16-384")

def set_model(args):
    if args.model_name == 'ViT-Tiny-16-224':
        model_class = vit_models.vit_tiny_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Tiny-16-384':
        model_class = vit_models.vit_tiny_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Small-16-224':
        model_class = vit_models.vit_small_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Small-16-384':
        model_class = vit_models.vit_small_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Base-16-224':
        model_class = vit_models.vit_base_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Base-16-384':
        model_class = vit_models.vit_base_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Large-16-224':
        model_class = vit_models.vit_large_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Large-16-384':
        model_class = vit_models.vit_large_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Huge-16-224':
        model_class = vit_models.vit_huge_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'ViT-Huge-16-384':
        model_class = vit_models.vit_huge_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")

    if args.model_name == 'UViT-Tiny-16-224':
        model_class = uvit_models.vit_tiny_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Tiny-16-384':
        model_class = uvit_models.vit_tiny_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Small-16-224':
        model_class = uvit_models.vit_small_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Small-16-384':
        model_class = uvit_models.vit_small_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Base-16-224':
        model_class = uvit_models.vit_base_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Base-16-384':
        model_class = uvit_models.vit_base_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Large-16-224':
        model_class = uvit_models.vit_large_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Large-16-384':
        model_class = uvit_models.vit_large_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Huge-16-224':
        model_class = uvit_models.vit_huge_patch16_224
        args.resolution = 224
        input("Trainng ViT model. Press Enter to continue...")
    elif args.model_name == 'UViT-Huge-16-384':
        model_class = uvit_models.vit_huge_patch16_384
        args.resolution = 384
        input("Trainng ViT model. Press Enter to continue...")

    return model_class, args
