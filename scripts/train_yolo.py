#!/usr/bin/env python3
"""
Train YOLOv8 Detector
======================
Fine-tune YOLOv8 on crowd/person detection dataset.

Usage:
    python scripts/train_yolo.py --config configs/pipeline_config.yaml
    python scripts/train_yolo.py --config configs/pipeline_config.yaml --resume
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import torch
from ultralytics import YOLO

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_gpu():
    """Check GPU availability and memory."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {device_name}")
        logger.info(f"Total VRAM: {total_memory:.2f} GB")
        return True
    else:
        logger.warning("No GPU available. Training will be slow on CPU.")
        return False


def create_data_yaml(config, output_path):
    """Create YOLO data.yaml file from config."""
    data_config = {
        'path': os.path.abspath(config['paths']['dataset_root']),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['person']
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    logger.info(f"Created data config at {output_path}")
    return output_path


def train_yolo(config, resume=False):
    """Train YOLOv8 model."""
    
    # Check GPU
    has_gpu = check_gpu()
    
    # Get training config
    yolo_config = config['yolo']
    train_config = yolo_config['training']
    aug_config = yolo_config['augmentation']
    
    # Create data.yaml
    data_yaml_path = Path(config['paths']['dataset_root']) / 'data_train.yaml'
    create_data_yaml(config, data_yaml_path)
    
    # Initialize model
    model_variant = yolo_config['model_variant']
    
    if resume and Path(config['paths']['yolo_weights']).exists():
        logger.info(f"Resuming training from {config['paths']['yolo_weights']}")
        model = YOLO(config['paths']['yolo_weights'])
    else:
        logger.info(f"Starting fresh training with {model_variant}")
        model = YOLO(f"{model_variant}.pt")
    
    # Output directory
    output_dir = Path(config['paths']['output_dir']) / 'yolo_training'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Adjust batch size for available VRAM
    batch_size = train_config['batch_size']
    if has_gpu:
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        if total_memory < 6:  # Less than 6GB VRAM
            batch_size = min(batch_size, 8)
            logger.info(f"Adjusted batch size to {batch_size} for {total_memory:.1f}GB VRAM")
    
    # Training arguments
    train_args = {
        'data': str(data_yaml_path),
        'epochs': train_config['epochs'],
        'batch': batch_size,
        'imgsz': train_config['imgsz'],
        'patience': train_config['patience'],
        'device': 0 if has_gpu else 'cpu',
        'workers': 4,
        'project': str(output_dir),
        'name': f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'auto',
        'verbose': True,
        'seed': 42,
        'deterministic': True,
        'single_cls': True,  # Single class (person)
        'rect': False,
        'cos_lr': True,
        'close_mosaic': 10,
        'resume': resume,
        
        # Learning rates
        'lr0': train_config['lr0'],
        'lrf': train_config['lrf'],
        'momentum': train_config['momentum'],
        'weight_decay': train_config['weight_decay'],
        'warmup_epochs': train_config['warmup_epochs'],
        'warmup_momentum': train_config['warmup_momentum'],
        
        # Loss weights
        'box': train_config['box'],
        'cls': train_config['cls'],
        'dfl': train_config['dfl'],
        
        # Augmentation
        'hsv_h': aug_config['hsv_h'],
        'hsv_s': aug_config['hsv_s'],
        'hsv_v': aug_config['hsv_v'],
        'degrees': aug_config['degrees'],
        'translate': aug_config['translate'],
        'scale': aug_config['scale'],
        'shear': aug_config['shear'],
        'perspective': aug_config['perspective'],
        'flipud': aug_config['flipud'],
        'fliplr': aug_config['fliplr'],
        'mosaic': aug_config['mosaic'],
        'mixup': aug_config['mixup'],
        
        # Mixed precision for faster training
        'amp': has_gpu,
    }
    
    logger.info("Starting YOLOv8 training with the following parameters:")
    for key, value in train_args.items():
        logger.info(f"  {key}: {value}")
    
    # Train
    results = model.train(**train_args)
    
    # Get best weights path
    best_weights = Path(output_dir) / train_args['name'] / 'weights' / 'best.pt'
    
    # Copy best weights to configured path
    if best_weights.exists():
        import shutil
        target_path = Path(config['paths']['yolo_weights'])
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_weights, target_path)
        logger.info(f"Copied best weights to {target_path}")
    
    return results


def validate_yolo(config):
    """Validate trained YOLOv8 model."""
    weights_path = config['paths']['yolo_weights']
    
    if not Path(weights_path).exists():
        logger.error(f"Weights not found at {weights_path}")
        return None
    
    model = YOLO(weights_path)
    
    # Create data.yaml
    data_yaml_path = Path(config['paths']['dataset_root']) / 'data_train.yaml'
    create_data_yaml(config, data_yaml_path)
    
    # Validate
    results = model.val(
        data=str(data_yaml_path),
        imgsz=config['yolo']['training']['imgsz'],
        batch=config['yolo']['training']['batch_size'],
        conf=config['yolo']['confidence_threshold'],
        iou=config['yolo']['iou_threshold'],
        device=0 if torch.cuda.is_available() else 'cpu',
    )
    
    logger.info("\nValidation Results:")
    logger.info(f"  mAP50: {results.box.map50:.4f}")
    logger.info(f"  mAP50-95: {results.box.map:.4f}")
    logger.info(f"  Precision: {results.box.mp:.4f}")
    logger.info(f"  Recall: {results.box.mr:.4f}")
    
    return results


def export_model(config, format='onnx'):
    """Export model to different formats."""
    weights_path = config['paths']['yolo_weights']
    
    if not Path(weights_path).exists():
        logger.error(f"Weights not found at {weights_path}")
        return None
    
    model = YOLO(weights_path)
    
    # Export
    export_path = model.export(
        format=format,
        imgsz=config['yolo']['training']['imgsz'],
        half=config['inference']['half_precision'],
        simplify=True,
    )
    
    logger.info(f"Model exported to {export_path}")
    return export_path


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 Detector')
    parser.add_argument('--config', type=str, default='configs/pipeline_config.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from last checkpoint')
    parser.add_argument('--validate', action='store_true',
                        help='Run validation only')
    parser.add_argument('--export', type=str, choices=['onnx', 'torchscript', 'tflite'],
                        help='Export model to specified format')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.validate:
        validate_yolo(config)
    elif args.export:
        export_model(config, format=args.export)
    else:
        train_yolo(config, resume=args.resume)


if __name__ == '__main__':
    main()
