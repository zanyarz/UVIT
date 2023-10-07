import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
#import torch.nn.functional as F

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
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.999), eps=1e-08)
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
    # checklist for to dos:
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

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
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

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return

    input("Showing All ViT-SAM Variants Ready for Training. Press Enter to continue...")
    print("ViT-SAM-Base-16")
    print("ViT-SAM-Large-16")
    print("ViT-SAM-Huge-16")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return

    input("Showing All UViT-SAM Variants Ready for Training. Press Enter to continue...")
    print("UViT-SAM-Base-16")
    print("UViT-SAM-Large-16")
    print("UViT-SAM-Huge-16")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    input("Showing All ViT-Hybrid Variants Ready for Training. Press Enter to continue...")
    print("ViT-Hybrid-Tiny-R26-S32-P8-224")
    print("ViT-Hybrid-Tiny-R26-S16-P8-384")
    print("ViT-Hybrid-Small-R26-S32-224")
    print("ViT-Hybrid-Small-R26-S16-384")
    print("ViT-Hybrid-Base-R26-S32-224")
    print("ViT-Hybrid-Base-R50-S16-224")
    print("ViT-Hybrid-Base-R50-S16-384")
    print("ViT-Hybrid-Large-R50-S32-224")
    print("ViT-Hybrid-Large-R50-S32-384")
    print("ViT-Hybrid-Small-R26D-S32-224")
    print("ViT-Hybrid-Small-R50D-S16-224")
    print("ViT-Hybrid-Base-R26D-S32-224")
    print("ViT-Hybrid-Base-R50D-S16-224")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    input("Showing All UViT-Hybrid Variants Ready for Training. Press Enter to continue...")
    print("UViT-Hybrid-Tiny-R26-S32-P8-224")
    print("UViT-Hybrid-Tiny-R26-S16-P8-384")
    print("UViT-Hybrid-Small-R26-S32-224")
    print("UViT-Hybrid-Small-R26-S16-384")
    print("UViT-Hybrid-Base-R26-S32-224")
    print("UViT-Hybrid-Base-R50-S16-224")
    print("UViT-Hybrid-Base-R50-S16-384")
    print("UViT-Hybrid-Large-R50-S32-224")
    print("UViT-Hybrid-Large-R50-S32-384")
    print("UViT-Hybrid-Small-R26D-S32-224")
    print("UViT-Hybrid-Small-R50D-S16-224")
    print("UViT-Hybrid-Base-R26D-S32-224")
    print("UViT-Hybrid-Base-R50D-S16-224")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    input("Showing All Semi-Unified ViT Variants Ready for Training. Press Enter to continue...")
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

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    # for all swin models
    input("Showing All Swin Variants Ready for Training. Press Enter to continue...")
    print("Swin-Tiny-224")
    print("Swin-Small-224")
    print("Swin-Base-224")
    print("Swin-Base-384")
    print("Swin-Large-224")
    print("Swin-Large-384")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    # for all uswin models
    input("Showing All USwin Variants Ready for Training. Press Enter to continue...")
    print("USwin-Tiny-224")
    print("USwin-Small-224")
    print("USwin-Base-224")
    print("USwin-Base-384")
    print("USwin-Large-224")
    print("USwin-Large-384")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    # for swin_v2_models
    input("Showing All Swin-V2 Variants Ready for Training. Press Enter to continue...")
    print("Swin-v2-Tiny-W16")
    print("Swin-v2-Tiny-W8")
    print("Swin-v2-Small-W16")
    print("Swin-v2-Small-W8") 
    print("Swin-v2-Base-W16")
    print("Swin-v2-Base-W12")
    print("Swin-v2-Base-W8")
    print("Swin-v2-Base-W12to16")
    print("Swin-v2-Base-W12to24")
    print("Swin-v2-Large-W12")
    print("Swin-v2-Large-W12to16")
    print("Swin-v2-Large-W12to24")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    # for uswin-v2 models
    input("Showing All USwin-V2 Variants Ready for Training. Press Enter to continue...")
    print("USwin-v2-Tiny-W16")
    print("USwin-v2-Tiny-W8")
    print("USwin-v2-Small-W16")
    print("USwin-v2-Small-W8") 
    print("USwin-v2-Base-W16")
    print("USwin-v2-Base-W12")
    print("USwin-v2-Base-W8")
    print("USwin-v2-Base-W12to16")
    print("USwin-v2-Base-W12to24")
    print("USwin-v2-Large-W12")
    print("USwin-v2-Large-W12to16")
    print("USwin-v2-Large-W12to24")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return
    
    # for uswin_semi_unified_models
    input("Showing All Semi-Unified Swin Variants Ready for Training. Press Enter to continue...")
    print("USwin-Tiny-224")
    print("USwin-Small-224")
    print("USwin-Base-224")
    print("USwin-Base-384")
    print("USwin-Large-224")
    print("USwin-Large-384")

    # show other models? press yes to continue
    break_switch = input("Do you want to see other models? Press 'yes' or 'y' to continue...")
    if break_switch.lower() == 'yes' or break_switch.lower() == 'y':
        pass
    else:
        return

    # for uswin_v2_semi_unified_models
    input("Showing All Semi-Unified Swin-V2 Variants Ready for Training. Press Enter to continue...")
    print("USwin-v2-Tiny-W16-Semi-Unified")
    print("USwin-v2-Tiny-W8-Semi-Unified")
    print("USwin-v2-Small-W16-Semi-Unified")
    print("USwin-v2-Small-W8-Semi-Unified") 
    print("USwin-v2-Base-W16-Semi-Unified")
    print("USwin-v2-Base-W12-Semi-Unified")
    print("USwin-v2-Base-W8-Semi-Unified")
    print("USwin-v2-Base-W12to16-Semi-Unified")
    print("USwin-v2-Base-W12to24-Semi-Unified")
    print("USwin-v2-Large-W12-Semi-Unified")
    print("USwin-v2-Large-W12to16-Semi-Unified")
    print("USwin-v2-Large-W12to24-Semi-Unified")
    print("######################################################################################################")
    print("End of Model List.")
    input("Press Enter to continue to training...")
    return


def set_model(args):
    ######################################################################################################
    # ViT MODELS & Unified ViT Models
    ######################################################################################################
    # import all vit models
    if args.model_name == 'ViT-Tiny-16-224':
        model_class = vit_models.vit_tiny_patch16_224
        args.resolution = 224
        input("Trainng ViT-Tiny-16-224 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Tiny-16-384':
        model_class = vit_models.vit_tiny_patch16_384
        args.resolution = 384
        input("Trainng ViT-Tiny-16-384 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Small-16-224':
        model_class = vit_models.vit_small_patch16_224
        args.resolution = 224
        input("Trainng ViT-Small-16-224 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Small-16-384':
        model_class = vit_models.vit_small_patch16_384
        args.resolution = 384
        input("Trainng ViT-Small-16-384 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Base-16-224':
        model_class = vit_models.vit_base_patch16_224
        args.resolution = 224
        input("Trainng ViT-Base-16-224 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Base-16-384':
        model_class = vit_models.vit_base_patch16_384
        args.resolution = 384
        input("Trainng ViT-Base-16-384 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Large-16-224':
        model_class = vit_models.vit_large_patch16_224
        args.resolution = 224
        input("Trainng ViT-Large-16-224 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Large-16-384':
        model_class = vit_models.vit_large_patch16_384
        args.resolution = 384
        input("Trainng ViT-Large-16-384 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Huge-16-224':
        model_class = vit_models.vit_huge_patch16_224
        args.resolution = 224
        input("Trainng ViT-Huge-16-224 model. Press Enter to continue...")
    elif args.model_name == 'ViT-Huge-16-384':
        model_class = vit_models.vit_huge_patch16_384
        args.resolution = 384
        input("Trainng ViT-Huge-16-384 model. Press Enter to continue...")
    
    
    # import all uvit models
    if args.model_name == 'UViT-Tiny-16-224':
        model_class = uvit_models.vit_tiny_patch16_224
        args.resolution = 224
        input("Trainng UViT-Tiny-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Tiny-16-384':
        model_class = uvit_models.vit_tiny_patch16_384
        args.resolution = 384
        input("Trainng UViT-Tiny-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Small-16-224':
        model_class = uvit_models.vit_small_patch16_224
        args.resolution = 224
        input("Trainng UViT-Small-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Small-16-384':
        model_class = uvit_models.vit_small_patch16_384
        args.resolution = 384
        input("Trainng UViT-Small-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Base-16-224':
        model_class = uvit_models.vit_base_patch16_224
        args.resolution = 224
        input("Trainng UViT-Base-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Base-16-384':
        model_class = uvit_models.vit_base_patch16_384
        args.resolution = 384
        input("Trainng UViT-Base-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Large-16-224':
        model_class = uvit_models.vit_large_patch16_224
        args.resolution = 224
        input("Trainng UViT-Large-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Large-16-384':
        model_class = uvit_models.vit_large_patch16_384
        args.resolution = 384
        input("Trainng UViT-Large-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Huge-16-224':
        model_class = uvit_models.vit_huge_patch16_224
        args.resolution = 224
        input("Trainng UViT- Huge-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Huge-16-384':
        model_class = uvit_models.vit_huge_patch16_384
        args.resolution = 384
        input("Trainng UViT-Huge-16-384 model. Press Enter to continue...")

    # import all ViT-SAM models
    if args.model_name == 'ViT-SAM-Base-16':
        model_class = vit_sam_models.samvit_base_patch16
        args.resolution = 1024
        input("Trainng ViT-Base-16 model with Resolution:1024. Press Enter to continue...")
    elif args.model_name == 'ViT-SAM-Large-16':
        model_class = vit_sam_models.samvit_large_patch16
        args.resolution = 1024
        input("Trainng ViT-Large-16 model with Resolution:1024. Press Enter to continue...")
    elif args.model_name == 'ViT-SAM-Huge-16':
        model_class = vit_sam_models.samvit_huge_patch16
        args.resolution = 1024
        input("Trainng ViT-Huge-16 model with Resolution:1024. Press Enter to continue...")
    
    #import all U-ViT-SAM models
    if args.model_name == 'UViT-SAM-Base-16':
        model_class = uvit_sam_models.samvit_base_patch16
        args.resolution = 1024
        input("Trainng UViT-Base-16-224 model with Resolution:1024. Press Enter to continue...")
    elif args.model_name == 'UViT-SAM-Large-16':
        model_class = uvit_sam_models.samvit_large_patch16
        args.resolution = 1024
        input("Trainng UViT-Large-16 model with Resolution:1024. Press Enter to continue...")
    elif args.model_name == 'UViT-SAM-Huge-16':
        model_class = uvit_sam_models.samvit_huge_patch16
        args.resolution = 1024
        input("Trainng UViT-Huge-16 model with Resolution:1024. Press Enter to continue...")

    # import all ViT-Hybrid models
    if args.model_name == 'ViT-Hybrid-Tiny-R26-S32-P8-224':
        model_class = vit_hybrid_models.vit_tiny_r_s16_p8_224
        args.resolution = 224
        input("Trainng ViT-Hybrid-Tiny-Resnet:26 model with following configs: | Stride:32 | Patch:8 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Tiny-R26-S16-P8-384':
        model_class = vit_hybrid_models.vit_tiny_r_s16_p8_384
        args.resolution = 384
        input("Trainng ViT-Hybrid-Tiny-Resnet:26 model with following configs: | Stride:16 | Patch:8 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Small-R26-S32-224':
        model_class = vit_hybrid_models.vit_small_r26_s32_224
        args.resolution = 224
        input("Trainng ViT-Hybrid-Small-Resnet:26 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Small-R26-S16-384':
        model_class = vit_hybrid_models.vit_small_r26_s16_384
        args.resolution = 384
        input("Trainng ViT-Hybrid-Small-Resnet:26 model with following configs: | Stride:16 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Base-R26-S32-224':
        model_class = vit_hybrid_models.vit_base_r26_s32_224
        args.resolution = 224
        input("Training ViT-Hybrid-Base-Resnet:26 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Base-R50-S16-224':
        model_class = vit_hybrid_models.vit_base_r50_s16_224
        args.resolution = 224
        input("Training ViT-Hybrid-Base-Resnet:50 model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Base-R50-S16-384':
        model_class = vit_hybrid_models.vit_base_r50_s16_384
        args.resolution = 384
        input("Training ViT-Hybrid-Base-Resnet:50 model with following configs: | Stride:16 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Large-R50-S32-224':
        model_class = vit_hybrid_models.vit_large_r50_s32_224
        input("Training ViT-Hybrid-Large-Resnet:50 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Large-R50-S32-384':
        model_class = vit_hybrid_models.vit_large_r50_s32_384
        args.resolution = 384
        input("Training ViT-Hybrid-Large-Resnet:50 model with following configs: | Stride:32 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Small-R26D-S32-224':
        model_class = vit_hybrid_models.vit_small_resnet26d_224
        args.resolution = 224
        input("Training ViT-Hybrid-Small-Resnet:26D model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Small-R50D-S16-224':
        model_class = vit_hybrid_models.vit_small_resnet50d_s16_224
        args.resolution = 224
        input("Training ViT-Hybrid-Small-Resnet:50D model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'ViT-Hybrid-Base-R26D-S32-224':
        model_class = vit_hybrid_models.vit_base_resnet26d_224
        args.resolution = 224
    elif args.model_name == 'ViT-Hybrid-Base-R50D-S16-224':
        model_class = vit_hybrid_models.vit_base_resnet50d_224
        args.resolution = 224
        input("Training ViT-Hybrid-Base-Resnet:50D model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    
    # import all UViT-Hybrid models
    if args.model_name == 'UViT-Hybrid-Tiny-R26-S32-P8-224':
        model_class = uvit_hybrid_models.vit_tiny_r_s16_p8_224
        args.resolution = 224
        input("Trainng UViT-Hybrid-Tiny-Resnet:26 model with following configs: | Stride:32 | Patch:8 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Tiny-R26-S16-P8-384':
        model_class = uvit_hybrid_models.vit_tiny_r_s16_p8_384
        args.resolution = 384
        input("Trainng UViT-Hybrid-Tiny-Resnet:26 model with following configs: | Stride:16 | Patch:8 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Small-R26-S32-224':
        model_class = uvit_hybrid_models.vit_small_r26_s32_224
        args.resolution = 224
        input("Trainng UViT-Hybrid-Small-Resnet:26 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Small-R26-S16-384':
        model_class = uvit_hybrid_models.vit_small_r26_s16_384
        args.resolution = 384
        input("Trainng UViT-Hybrid-Small-Resnet:26 model with following configs: | Stride:16 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Base-R26-S32-224':
        model_class = uvit_hybrid_models.vit_base_r26_s32_224
        args.resolution = 224
        input("Training UViT-Hybrid-Base-Resnet:26 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Base-R50-S16-224':
        model_class = uvit_hybrid_models.vit_base_r50_s16_224
        args.resolution = 224
        input("Training UViT-Hybrid-Base-Resnet:50 model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Base-R50-S16-384':
        model_class = uvit_hybrid_models.vit_base_r50_s16_384
        args.resolution = 384
        input("Training UViT-Hybrid-Base-Resnet:50 model with following configs: | Stride:16 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Large-R50-S32-224':
        model_class = uvit_hybrid_models.vit_large_r50_s32_224
        input("Training UViT-Hybrid-Large-Resnet:50 model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Large-R50-S32-384':
        model_class = uvit_hybrid_models.vit_large_r50_s32_384
        args.resolution = 384
        input("Training UViT-Hybrid-Large-Resnet:50 model with following configs: | Stride:32 | Patch:16 | Resolution:384. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Small-R26D-S32-224':
        model_class = uvit_hybrid_models.vit_small_resnet26d_224
        args.resolution = 224
        input("Training ViT-Hybrid-Small-Resnet:26D model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Small-R50D-S16-224':
        model_class = uvit_hybrid_models.vit_small_resnet50d_s16_224
        args.resolution = 224
        input("Training UViT-Hybrid-Small-Resnet:50D model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Base-R26D-S32-224':
        model_class = uvit_hybrid_models.vit_base_resnet26d_224
        args.resolution = 224
        input("Training UViT-Hybrid-Base-Resnet:26D model with following configs: | Stride:32 | Patch:16 | Resolution:224. Press Enter to continue...")
    elif args.model_name == 'UViT-Hybrid-Base-R50D-S16-224':
        model_class = uvit_hybrid_models.vit_base_resnet50d_224
        args.resolution = 224
        input("Training UViT-Hybrid-Base-Resnet:50D model with following configs: | Stride:16 | Patch:16 | Resolution:224. Press Enter to continue...")
    
    # import all uvit_semi_unified_models
    if args.model_name == 'UViT-Semi-Unified-Tiny-224':
        model_class = uvit_semi_unified_models.vit_tiny_patch16_224
        args.resolution = 224
        input("Trainng UViT-Semi-Unified-Tiny-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Tiny-16-384':
        model_class = uvit_semi_unified_models.vit_tiny_patch16_384
        args.resolution = 384
        input("Trainng UViT-Semi-Unified-Tiny-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Small-16-224':
        model_class = uvit_semi_unified_models.vit_small_patch16_224
        args.resolution = 224
        input("Trainng UViT-Semi-Unified-Small-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Small-16-384':
        model_class = uvit_semi_unified_models.vit_small_patch16_384
        args.resolution = 384
        input("Trainng UViT-Semi-Unified-Small-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Base-16-224':
        model_class = uvit_semi_unified_models.vit_base_patch16_224
        args.resolution = 224
        input("Trainng UViT-Semi-Unified-Base-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Base-16-384':
        model_class = uvit_semi_unified_models.vit_base_patch16_384
        args.resolution = 384
        input("Trainng UViT-Semi-Unified-Base-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Large-16-224':
        model_class = uvit_semi_unified_models.vit_large_patch16_224
        args.resolution = 224
        input("Trainng UViT-Semi-Unified-Large-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Large-16-384':
        model_class = uvit_semi_unified_models.vit_large_patch16_384
        args.resolution = 384
        input("Trainng UViT-Semi-Unified-Large-16-384 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Huge-16-224':
        model_class = uvit_semi_unified_models.vit_huge_patch16_224
        args.resolution = 224
        input("Trainng UViT-Semi-Unified-Huge-16-224 model. Press Enter to continue...")
    elif args.model_name == 'UViT-Semi-Unified-Huge-16-384':
        model_class = uvit_semi_unified_models.vit_huge_patch16_384
        args.resolution = 384
        input("Trainng UViT-Huge-16-384 model. Press Enter to continue...")

    ######################################################################################################
    # SWIN MODELS
    ######################################################################################################

    # import all swin models
    if args.model_name == 'Swin-Tiny-224':
        model_class = swin_models.swin_tiny_patch4_window7_224
        args.resolution = 224
        input("Trainng Swin-Tiny-224 model. Press Enter to continue...")
    elif args.model_name == 'Swin-Small-224':
        model_class = swin_models.swin_small_patch4_window7_224
        args.resolution = 224
        input("Trainng Swin-Small-224 model. Press Enter to continue...")
    elif args.model_name == 'Swin-Base-224':
        model_class = swin_models.swin_base_patch4_window7_224
        args.resolution = 224
        input("Trainng Swin-Base-224 model. Press Enter to continue...")
    elif args.model_name == 'Swin-Base-384':
        model_class = swin_models.swin_base_patch4_window7_384
        args.resolution = 384
        input("Trainng Swin-Base-384 model. Press Enter to continue...")
    elif args.model_name == 'Swin-Large-224':
        model_class = swin_models.swin_large_patch4_window7_224
        args.resolution = 224
        input("Trainng Swin-Large-224 model. Press Enter to continue...")
    elif args.model_name == 'Swin-Large-384':
        model_class = swin_models.swin_large_patch4_window7_384
        args.resolution = 384
        input("Trainng Swin-Large-384 model. Press Enter to continue...")
    

    # import all uswin models
    if args.model_name == 'USwin-Tiny-224':
        model_class = uswin_models.swin_tiny_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Tiny-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Small-224':
        model_class = uswin_models.swin_small_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Small-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Base-224':
        model_class = uswin_models.swin_base_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Base-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Base-384':
        model_class = uswin_models.swin_base_patch4_window7_384
        args.resolution = 384
        input("Trainng USwin-Base-384 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Large-224':
        model_class = uswin_models.swin_large_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Large-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Large-384':
        model_class = uswin_models.swin_large_patch4_window7_384
        args.resolution = 384
        input("Trainng USwin-Large-384 model. Press Enter to continue...")

    # import all swin-v2 models
    if args.model_name=="Swin-v2-Tiny-W16":
        model_class = swin_v2_models.swinv2_tiny_window16_256
        args.resolution = 224
        input("Trainng Swin-v2-Tiny-W16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Tiny-W8":
        model_class = swin_v2_models.swinv2_tiny_window8_256
        args.resolution = 224
        input("Trainng Swin-v2-Tiny-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Small-W16":
        model_class = swin_v2_models.swinv2_small_window16_256
        args.resolution = 224
        input("Trainng Swin-v2-Small-W7 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Small-W8":
        model_class = swin_v2_models.swinv2_small_window8_256
        args.resolution = 224
        input("Trainng Swin-v2-Small-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Base-W16":
        model_class = swin_v2_models.swinv2_base_window16_256
        args.resolution = 224
        input("Trainng Swin-v2-Base-W16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Base-W12":
        model_class = swin_v2_models.swinv2_base_window12_256
        args.resolution = 224
        input("Trainng Swin-v2-Base-W12 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Base-W8":
        model_class = swin_v2_models.swinv2_base_window8_256
        args.resolution = 224
        input("Trainng Swin-v2-Base-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Base-W12to16":
        model_class = swin_v2_models.swinv2_base_window12to16_192to256
    elif args.model_name=="Swin-v2-Base-W12to24":
        model_class = swin_v2_models.swinv2_base_window12to24_192to384
        args.resolution = 224
        input("Trainng Swin-v2-Base-W12to24 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Large-W12":
        model_class = swin_v2_models.swinv2_large_window12_192
        args.resolution = 224
        input("Trainng Swin-v2-Large-W12 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-LargeW12to16":
        model_class = swin_v2_models.swinv2_large_window12to16_192to256
        args.resolution = 224
        input("Trainng Swin-v2-Large-W12to16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="Swin-v2-Large-W12to24":
        model_class = swin_v2_models.swinv2_large_window12to24_192to384
        args.resolution = 224
        input("Trainng Swin-v2-Large-W12to24 model. Resolution:224x224. Press Enter to continue...")

    # import all uswin-v2 models
    if args.model_name=="USwin-v2-Tiny-W16":
        model_class = uswin_v2_models.swinv2_tiny_window16_256
        args.resolution = 224
        input("Trainng USwin-v2-Tiny-W16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Tiny-W8":
        model_class = uswin_v2_models.swinv2_tiny_window8_256
        args.resolution = 224
        input("Trainng USwin-v2-Tiny-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Small-W16":
        model_class = uswin_v2_models.swinv2_small_window16_256
        args.resolution = 224
        input("Trainng USwin-v2-Small-W7 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Small-W8":
        model_class = uswin_v2_models.swinv2_small_window8_256
        args.resolution = 224
        input("Trainng USwin-v2-Small-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Base-W16":
        model_class = uswin_v2_models.swinv2_base_window16_256
        args.resolution = 224
        input("Trainng USwin-v2-Base-W16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Base-W12":
        model_class = uswin_v2_models.swinv2_base_window12_256
        args.resolution = 224
        input("Trainng USwin-v2-Base-W12 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Base-W8":
        model_class = uswin_v2_models.swinv2_base_window8_256
        args.resolution = 224
        input("Trainng USwin-v2-Base-W8 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Base-W12to16":
        model_class = uswin_v2_models.swinv2_base_window12to16_192to256
    elif args.model_name=="USwin-v2-Base-W12to24":
        model_class = uswin_v2_models.swinv2_base_window12to24_192to384
        args.resolution = 224
        input("Trainng USwin-v2-Base-W12to24 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Large-W12":
        model_class = uswin_v2_models.swinv2_large_window12_192
        args.resolution = 224
        input("Trainng USwin-v2-Large-W12 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-LargeW12to16":
        model_class = uswin_v2_models.swinv2_large_window12to16_192to256
        args.resolution = 224
        input("Trainng USwin-v2-Large-W12to16 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Large-W12to24":
        model_class = uswin_v2_models.swinv2_large_window12to24_192to384
        args.resolution = 224
        input("Trainng USwin-v2-Large-W12to24 model. Resolution:224x224. Press Enter to continue...")
    
    # import all models for uswin_semi_unified_models
    if args.model_name == 'USwin-Semi-Unified-Tiny-224':
        model_class = uswin_semi_unified_models.swin_tiny_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Semi-Unified-Tiny-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Semi-Unified-Small-224':
        model_class = uswin_semi_unified_models.swin_small_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Semi-Unified-Small-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Semi-Unified-Base-224':
        model_class = uswin_semi_unified_models.swin_base_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Semi-Unified-Base-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Semi-Unified-Base-384':
        model_class = uswin_semi_unified_models.swin_base_patch4_window7_384
        args.resolution = 384
        input("Trainng USwin-Semi-Unified-Base-384 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Semi-Unified-Large-224':
        model_class = uswin_semi_unified_models.swin_large_patch4_window7_224
        args.resolution = 224
        input("Trainng USwin-Semi-Unified-Large-224 model. Press Enter to continue...")
    elif args.model_name == 'USwin-Semi-Unified-Semi-Unified-Large-384':
        model_class = uswin_semi_unified_models.swin_large_patch4_window7_384
        args.resolution = 384
        input("Trainng USwin-Semi-Unified-Large-384 model. Press Enter to continue...")

    # import all models for uswin_v2_semi_unified_models
    if args.model_name=="USwin-v2-Tiny-W16-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_tiny_window16_256
        args.resolution = 224
        input("Trainng USwin-v2-Tiny-W16-Semi-Unified-224 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Tiny-W8-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_tiny_window8_256
        args.resolution = 224
        input("Trainng USwin-v2-Tiny-W8-Semi-Unified-224 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Small-W16-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_small_window16_256
        args.resolution = 224
        input("Trainng USwin-v2-Small-W7-Semi-Unified-224 model. Resolution:224x224. Press Enter to continue...")
    elif args.model_name=="USwin-v2-Small-W8-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_small_window8_256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Base-W16-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_base_window16_256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Base-W12-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_base_window12_256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Base-W8-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_base_window8_256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Base-W12to16-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_base_window12to16_192to256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Base-W12to24-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_base_window12to24_192to384
        args.resolution = 224
    elif args.model_name=="USwin-v2-Large-W12-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_large_window12_192
        args.resolution = 224
    elif args.model_name=="USwin-v2-Large-W12to16-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_large_window12to16_192to256
        args.resolution = 224
    elif args.model_name=="USwin-v2-Large-W12to24-Semi-Unified":
        model_class = uswin_v2_semi_unified_models.swinv2_large_window12to24_192to384
        args.resolution = 224
    
    return model_class, args











