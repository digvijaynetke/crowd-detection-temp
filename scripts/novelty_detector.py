#!/usr/bin/env python3
"""
Novelty Detection for Headwear
===============================
Detect people wearing turban, caps, hats, or pheta using outlier detection.

Approach:
1. Extract head region from detected person bounding boxes
2. Extract features using pretrained CNN
3. Use Isolation Forest / One-Class SVM to detect outliers (novel headwear)

Usage:
    python scripts/novelty_detector.py --config configs/pipeline_config.yaml --image path/to/image.jpg
    python scripts/novelty_detector.py --config configs/pipeline_config.yaml --train path/to/normal_heads/
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import pickle

import yaml
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HeadFeatureExtractor:
    """Extract features from head regions using pretrained CNN."""
    
    def __init__(self, model_name='mobilenet_v2', device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        # Load pretrained model
        if model_name == 'mobilenet_v2':
            self.model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
            self.feature_dim = 1280
        elif model_name == 'resnet18':
            self.model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.feature_dim = 512
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Remove classifier to get features
        if model_name == 'mobilenet_v2':
            self.model.classifier = nn.Identity()
        else:
            self.model.fc = nn.Identity()
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Initialized {model_name} feature extractor (dim={self.feature_dim})")
    
    def extract(self, image):
        """
        Extract features from a head region image.
        
        Args:
            image: PIL Image or numpy array (BGR)
        
        Returns:
            Feature vector (numpy array)
        """
        if isinstance(image, np.ndarray):
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        x = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(x)
            features = features.squeeze().cpu().numpy()
        
        # Flatten if needed
        if features.ndim > 1:
            features = features.flatten()
        
        return features
    
    def extract_batch(self, images):
        """Extract features from multiple images."""
        batch = []
        for img in images:
            if isinstance(img, np.ndarray):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
            batch.append(self.transform(img))
        
        batch = torch.stack(batch).to(self.device)
        
        with torch.no_grad():
            features = self.model(batch)
            features = features.cpu().numpy()
        
        # Flatten if needed
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        return features


class NoveltyDetector:
    """Detect novel headwear (turban, caps, hats, pheta) using outlier detection."""
    
    def __init__(self, config):
        self.config = config
        self.novelty_config = config['novelty_detection']
        
        # Initialize feature extractor
        self.feature_extractor = HeadFeatureExtractor(
            model_name=self.novelty_config['feature_extractor']
        )
        
        # Initialize outlier detector
        method = self.novelty_config['method']
        contamination = self.novelty_config['contamination']
        
        if method == 'isolation_forest':
            self.detector = IsolationForest(
                n_estimators=self.novelty_config['n_estimators'],
                contamination=contamination,
                random_state=42,
                n_jobs=-1
            )
        elif method == 'one_class_svm':
            self.detector = OneClassSVM(
                kernel='rbf',
                nu=contamination,
                gamma='auto'
            )
        elif method == 'lof':
            self.detector = LocalOutlierFactor(
                n_neighbors=20,
                contamination=contamination,
                novelty=True
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.scaler = StandardScaler()
        self.is_trained = False
        
        logger.info(f"Initialized {method} novelty detector")
    
    def extract_head_region(self, frame, person_bbox, head_config=None):
        """
        Extract head region from person bounding box.
        
        Args:
            frame: Full frame (numpy array)
            person_bbox: [x1, y1, x2, y2] person bounding box
            head_config: Head region configuration
        
        Returns:
            Head region image (numpy array) or None
        """
        if head_config is None:
            head_config = self.novelty_config['head_region']
        
        x1, y1, x2, y2 = map(int, person_bbox)
        h, w = frame.shape[:2]
        
        # Clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # Calculate head region
        person_height = y2 - y1
        person_width = x2 - x1
        
        top_ratio = head_config['top_ratio']
        bottom_ratio = head_config['bottom_ratio']
        padding = head_config['padding']
        
        # Head is top portion of person bbox
        head_y1 = y1 + int(person_height * top_ratio)
        head_y2 = y1 + int(person_height * bottom_ratio)
        
        # Add padding
        pad_x = int(person_width * padding)
        pad_y = int((head_y2 - head_y1) * padding)
        
        head_x1 = max(0, x1 - pad_x)
        head_x2 = min(w, x2 + pad_x)
        head_y1 = max(0, head_y1 - pad_y)
        head_y2 = min(h, head_y2 + pad_y)
        
        # Validate region
        if head_x2 <= head_x1 or head_y2 <= head_y1:
            return None
        
        head_region = frame[head_y1:head_y2, head_x1:head_x2]
        
        # Check minimum size
        if head_region.shape[0] < 20 or head_region.shape[1] < 20:
            return None
        
        return head_region
    
    def train(self, normal_head_images):
        """
        Train the novelty detector on normal (no headwear) head images.
        
        Args:
            normal_head_images: List of head region images
        """
        logger.info(f"Training novelty detector on {len(normal_head_images)} normal head images...")
        
        # Extract features
        features = []
        for img in tqdm(normal_head_images, desc="Extracting features"):
            feat = self.feature_extractor.extract(img)
            features.append(feat)
        
        features = np.array(features)
        logger.info(f"Feature matrix shape: {features.shape}")
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train detector
        logger.info("Fitting outlier detector...")
        self.detector.fit(features_scaled)
        
        self.is_trained = True
        logger.info("Training complete!")
    
    def train_from_directory(self, directory):
        """Train from a directory of normal head images."""
        directory = Path(directory)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        images = []
        for img_path in directory.iterdir():
            if img_path.suffix.lower() in image_extensions:
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append(img)
        
        if not images:
            logger.error(f"No images found in {directory}")
            return
        
        self.train(images)
    
    def train_from_detections(self, frames_with_boxes, min_samples=100):
        """
        Train from detected person boxes in frames.
        Assumes most people don't have notable headwear (normal distribution).
        """
        head_images = []
        
        for frame, boxes in tqdm(frames_with_boxes, desc="Extracting heads"):
            for box in boxes:
                head = self.extract_head_region(frame, box)
                if head is not None:
                    head_images.append(head)
                
                if len(head_images) >= min_samples * 2:
                    break
            
            if len(head_images) >= min_samples * 2:
                break
        
        if len(head_images) < min_samples:
            logger.warning(f"Only found {len(head_images)} head images (wanted {min_samples})")
        
        self.train(head_images)
    
    def predict(self, head_image):
        """
        Predict if head image contains novelty (unusual headwear).
        
        Returns:
            is_novel: bool
            score: float (lower = more novel/outlier)
        """
        if not self.is_trained:
            logger.warning("Detector not trained! Call train() first.")
            return False, 0.0
        
        features = self.feature_extractor.extract(head_image)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict (-1 = outlier/novel, 1 = normal)
        prediction = self.detector.predict(features_scaled)[0]
        
        # Get anomaly score
        if hasattr(self.detector, 'score_samples'):
            score = self.detector.score_samples(features_scaled)[0]
        else:
            score = self.detector.decision_function(features_scaled)[0]
        
        is_novel = prediction == -1
        
        return is_novel, float(score)
    
    def detect_in_frame(self, frame, person_boxes):
        """
        Detect novel headwear in a frame for all detected persons.
        
        Args:
            frame: Full frame (numpy array)
            person_boxes: List of [x1, y1, x2, y2] person bounding boxes
        
        Returns:
            List of (box, is_novel, score) for each person
        """
        results = []
        
        for box in person_boxes:
            head_region = self.extract_head_region(frame, box)
            
            if head_region is None:
                results.append((box, False, 0.0))
                continue
            
            is_novel, score = self.predict(head_region)
            results.append((box, is_novel, score))
        
        return results
    
    def save(self, path):
        """Save trained model to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            'detector': self.detector,
            'scaler': self.scaler,
            'is_trained': self.is_trained,
            'config': self.novelty_config
        }
        
        joblib.dump(save_dict, path)
        logger.info(f"Saved novelty detector to {path}")
    
    def load(self, path):
        """Load trained model from file."""
        path = Path(path)
        
        if not path.exists():
            logger.error(f"Model file not found: {path}")
            return False
        
        save_dict = joblib.load(path)
        
        self.detector = save_dict['detector']
        self.scaler = save_dict['scaler']
        self.is_trained = save_dict['is_trained']
        
        logger.info(f"Loaded novelty detector from {path}")
        return True


def visualize_detections(frame, results, output_path=None):
    """
    Visualize novelty detection results on frame.
    
    Args:
        frame: Input frame
        results: List of (box, is_novel, score) tuples
        output_path: Optional path to save visualization
    """
    vis_frame = frame.copy()
    
    for box, is_novel, score in results:
        x1, y1, x2, y2 = map(int, box)
        
        # Color based on novelty
        if is_novel:
            color = (0, 0, 255)  # Red for novel (headwear detected)
            label = f"HEADWEAR ({score:.2f})"
        else:
            color = (0, 255, 0)  # Green for normal
            label = f"Normal ({score:.2f})"
        
        # Draw bounding box
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis_frame, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)
        cv2.putText(vis_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if output_path:
        cv2.imwrite(str(output_path), vis_frame)
    
    return vis_frame


def main():
    parser = argparse.ArgumentParser(description='Novelty Detection for Headwear')
    parser.add_argument('--config', type=str, default='configs/pipeline_config.yaml',
                        help='Path to config file')
    parser.add_argument('--train', type=str, default=None,
                        help='Path to directory of normal head images for training')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to image for inference')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for visualization')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize detector
    detector = NoveltyDetector(config)
    
    # Model path
    model_path = Path(config['paths']['novelty_model'])
    
    if args.train:
        # Training mode
        detector.train_from_directory(args.train)
        detector.save(model_path)
    
    elif args.image:
        # Inference mode
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}. Train first with --train")
            logger.info("\nTo generate training data automatically:")
            logger.info("1. Run YOLO detection on crowd images")
            logger.info("2. Extract head regions from detected persons")
            logger.info("3. Use extracted heads as training data")
            return
        
        detector.load(model_path)
        
        # Load image
        image = cv2.imread(args.image)
        if image is None:
            logger.error(f"Could not load image: {args.image}")
            return
        
        # Detect persons using YOLO
        from ultralytics import YOLO
        yolo_path = config['paths']['yolo_weights']
        if not Path(yolo_path).exists():
            yolo_path = 'yolov8n.pt'
        
        yolo = YOLO(yolo_path)
        results = yolo(image, verbose=False)
        
        # Get person boxes
        person_boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                person_boxes.append([x1, y1, x2, y2])
        
        logger.info(f"Found {len(person_boxes)} persons")
        
        # Detect novelty
        novelty_results = detector.detect_in_frame(image, person_boxes)
        
        # Count novelties
        num_novel = sum(1 for _, is_novel, _ in novelty_results if is_novel)
        logger.info(f"Detected {num_novel} persons with notable headwear")
        
        # Visualize
        output_path = args.output or 'novelty_detection_result.jpg'
        vis_frame = visualize_detections(image, novelty_results, output_path)
        logger.info(f"Saved visualization to {output_path}")
    
    else:
        logger.info("Usage:")
        logger.info("  Train: python scripts/novelty_detector.py --train path/to/normal_heads/")
        logger.info("  Infer: python scripts/novelty_detector.py --image path/to/image.jpg")


if __name__ == '__main__':
    main()
