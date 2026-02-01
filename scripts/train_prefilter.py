#!/usr/bin/env python3
"""
Train Prefilter Model (MobileNetV2)
====================================
Binary classifier: crowd vs no-crowd
Used as Stage 1 to skip expensive YOLO inference on empty frames.

Usage:
    python scripts/train_prefilter.py --config configs/pipeline_config.yaml
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CrowdDataset(Dataset):
    """
    Dataset for crowd/no-crowd classification.
    
    Labels are derived from YOLO annotation files:
    - crowd: image has >= 1 person annotation
    - no-crowd: image has 0 person annotations (empty label file or no file)
    """
    
    def __init__(self, images_dir, labels_dir, transform=None, min_persons_for_crowd=1):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform = transform
        self.min_persons = min_persons_for_crowd
        
        # Collect all images and their labels
        self.samples = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for img_path in self.images_dir.iterdir():
            if img_path.suffix.lower() in image_extensions:
                # Find corresponding label file
                label_path = self.labels_dir / f"{img_path.stem}.txt"
                
                # Count persons in label file
                num_persons = 0
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                        # Count lines with class 0 (person)
                        num_persons = sum(1 for line in lines if line.strip() and line.strip().split()[0] == '0')
                
                # Binary label: 1 = crowd, 0 = no-crowd
                label = 1 if num_persons >= self.min_persons else 0
                self.samples.append((img_path, label))
        
        logger.info(f"Loaded {len(self.samples)} samples from {images_dir}")
        crowd_count = sum(1 for _, l in self.samples if l == 1)
        logger.info(f"  Crowd: {crowd_count}, No-crowd: {len(self.samples) - crowd_count}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class PrefilterModel(nn.Module):
    """MobileNetV2-based binary classifier for crowd detection."""
    
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Load pretrained MobileNetV2
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights)
        
        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def predict_proba(self, x):
        """Return softmax probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


def get_transforms(config, is_train=True):
    """Get data transforms based on config."""
    input_size = config['prefilter']['input_size']
    aug_config = config['prefilter']['augmentation']
    
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                input_size,
                scale=tuple(aug_config['random_crop_scale'])
            ),
            transforms.RandomHorizontalFlip() if aug_config['horizontal_flip'] else transforms.Lambda(lambda x: x),
            transforms.RandomRotation(aug_config['rotation_degrees']),
            transforms.ColorJitter(
                brightness=aug_config['color_jitter']['brightness'],
                contrast=aug_config['color_jitter']['contrast'],
                saturation=aug_config['color_jitter']['saturation'],
                hue=aug_config['color_jitter']['hue']
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss/len(pbar):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validating'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return running_loss / len(dataloader), correct / total, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(description='Train Prefilter Model')
    parser.add_argument('--config', type=str, default='configs/pipeline_config.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create output directories
    output_dir = Path(config['paths']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path('models')
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Get training config
    train_config = config['prefilter']['training']
    
    # Create datasets
    train_transform = get_transforms(config, is_train=True)
    val_transform = get_transforms(config, is_train=False)
    
    train_dataset = CrowdDataset(
        config['paths']['train_images'],
        config['paths']['train_labels'],
        transform=train_transform
    )
    
    val_dataset = CrowdDataset(
        config['paths']['valid_images'],
        config['paths']['valid_labels'],
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model
    model = PrefilterModel(
        num_classes=config['prefilter']['num_classes'],
        pretrained=True
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config['learning_rate'],
        weight_decay=train_config['weight_decay']
    )
    
    # Learning rate scheduler
    if train_config['scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=train_config['epochs'] - train_config['warmup_epochs']
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint['best_acc']
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    logger.info("Starting training...")
    for epoch in range(start_epoch, train_config['epochs']):
        logger.info(f"\nEpoch {epoch+1}/{train_config['epochs']}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion, device)
        
        # Update scheduler (after warmup)
        if epoch >= train_config['warmup_epochs']:
            scheduler.step()
        
        # Log metrics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': config['prefilter']
            }, config['paths']['prefilter_weights'])
            
            logger.info(f"Saved best model with accuracy: {best_acc*100:.2f}%")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= train_config['early_stopping_patience']:
            logger.info(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    # Final evaluation
    logger.info("\n" + "="*50)
    logger.info("Final Evaluation on Validation Set")
    logger.info("="*50)
    
    # Load best model
    checkpoint = torch.load(config['paths']['prefilter_weights'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    _, final_acc, final_preds, final_labels = validate(model, val_loader, criterion, device)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        final_labels, final_preds,
        target_names=['no-crowd', 'crowd']
    ))
    
    # Confusion matrix
    cm = confusion_matrix(final_labels, final_preds)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'prefilter_training_history.png', dpi=150)
    logger.info(f"Saved training history plot to {output_dir / 'prefilter_training_history.png'}")
    
    logger.info(f"\nTraining complete! Best accuracy: {best_acc*100:.2f}%")
    logger.info(f"Model saved to: {config['paths']['prefilter_weights']}")


if __name__ == '__main__':
    main()
