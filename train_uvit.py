# this is a code for training timm.models.vit_base_patch16_224 on imagenet dataset
# the path to dataset is: /imagenet/train and /imagenet/val

import os
import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch import nn, optim
from timm import create_model
from timm.data import resolve_data_config
from timm.utils import AverageMeter, accuracy
from tqdm import tqdm

# Define the configuration for training
model_name = 'vit_base_patch16_224'  # Choose the ViT model architecture
batch_size = 64
num_epochs = 50
lr = 0.001
momentum = 0.9
weight_decay = 1e-4
image_size = 224
num_classes = 1000  # Number of ImageNet classes
data_dir = '/imagenet/train'  # Path to the ImageNet training dataset

# Create the model
def create_vit_model():
    model = create_model(
        model_name,
        pretrained=True,  # Set to True to use a pre-trained model
        num_classes=num_classes,
        in_chans=3  # RGB images
    )
    return model

# Data augmentation and normalization
def create_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.2),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

# Load the ImageNet dataset
def load_imagenet_data(data_dir, batch_size):
    train_transform = create_transforms()
    train_dataset = ImageFolder(data_dir, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return train_loader

# Set up the loss function and optimizer
def setup_optimizer(model):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    return criterion, optimizer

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

# Main function to train a ViT model on ImageNet
def main():
    model = create_vit_model()
    train_loader = load_imagenet_data(data_dir, batch_size)
    criterion, optimizer = setup_optimizer(model)
    train(model, train_loader, criterion, optimizer, num_epochs)

if __name__ == '__main__':
    main()