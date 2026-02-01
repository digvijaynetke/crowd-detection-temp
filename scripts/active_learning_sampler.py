#!/usr/bin/env python3
"""
Active Learning Sampler
========================
Select the most informative frames from unlabeled videos for human annotation.

Strategies:
1. Uncertainty Sampling - Select frames where model is least confident
2. Diversity Sampling - Select diverse frames using clustering
3. Hybrid - Combine uncertainty and diversity

Usage:
    python scripts/active_learning_sampler.py --config configs/pipeline_config.yaml
    python scripts/active_learning_sampler.py --config configs/pipeline_config.yaml --strategy uncertainty
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import random

import yaml
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image
from tqdm import tqdm
import json
import shutil

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract features from frames using MobileNetV2."""
    
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load pretrained MobileNetV2
        self.model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])  # Remove classifier
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract(self, frame):
        """Extract feature vector from a frame."""
        # Convert BGR to RGB
        if isinstance(frame, np.ndarray):
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
        
        # Transform and extract features
        x = self.transform(frame).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(x)
            features = features.squeeze().cpu().numpy()
        
        return features
    
    def extract_batch(self, frames):
        """Extract features from multiple frames."""
        batch = []
        for frame in frames:
            if isinstance(frame, np.ndarray):
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
            batch.append(self.transform(frame))
        
        batch = torch.stack(batch).to(self.device)
        
        with torch.no_grad():
            features = self.model(batch)
            features = features.squeeze().cpu().numpy()
        
        return features


class UncertaintySampler:
    """Select frames based on model uncertainty."""
    
    def __init__(self, model_path, config):
        self.model = YOLO(model_path)
        self.config = config
        self.metric = config['active_learning']['uncertainty']['metric']
    
    def compute_uncertainty(self, frame):
        """
        Compute uncertainty score for a frame.
        
        Metrics:
        - entropy: Higher entropy = more uncertain
        - margin: Smaller margin between top confidences = more uncertain
        - least_confidence: Lower max confidence = more uncertain
        """
        results = self.model(frame, verbose=False)
        
        if len(results[0].boxes) == 0:
            # No detections - high uncertainty
            return 1.0
        
        confidences = results[0].boxes.conf.cpu().numpy()
        
        if self.metric == 'entropy':
            # Entropy of confidence distribution
            probs = confidences / (confidences.sum() + 1e-6)
            entropy = -np.sum(probs * np.log(probs + 1e-6))
            return entropy
        
        elif self.metric == 'margin':
            # Margin between top two confidences
            if len(confidences) < 2:
                return 1.0 - confidences[0]
            sorted_conf = np.sort(confidences)[::-1]
            margin = sorted_conf[0] - sorted_conf[1]
            return 1.0 - margin  # Lower margin = more uncertain
        
        elif self.metric == 'least_confidence':
            # 1 - max confidence
            return 1.0 - confidences.max()
        
        else:
            # Default: average confidence inverted
            return 1.0 - confidences.mean()
    
    def sample(self, frames_data, n_samples):
        """
        Sample most uncertain frames.
        
        Args:
            frames_data: List of (frame_path, frame) tuples
            n_samples: Number of samples to select
        
        Returns:
            Selected frame indices
        """
        uncertainties = []
        
        logger.info("Computing uncertainty scores...")
        for path, frame in tqdm(frames_data):
            score = self.compute_uncertainty(frame)
            uncertainties.append(score)
        
        # Select top uncertain frames
        indices = np.argsort(uncertainties)[::-1][:n_samples]
        
        return indices.tolist(), [uncertainties[i] for i in indices]


class DiversitySampler:
    """Select diverse frames using clustering."""
    
    def __init__(self, config):
        self.config = config
        self.n_clusters = config['active_learning']['diversity']['n_clusters']
        self.feature_extractor = FeatureExtractor()
    
    def sample(self, frames_data, n_samples):
        """
        Sample diverse frames using K-means clustering.
        
        Args:
            frames_data: List of (frame_path, frame) tuples
            n_samples: Number of samples to select
        
        Returns:
            Selected frame indices
        """
        logger.info("Extracting features for diversity sampling...")
        
        # Extract features
        features = []
        for path, frame in tqdm(frames_data):
            feat = self.feature_extractor.extract(frame)
            features.append(feat)
        
        features = np.array(features)
        
        # K-means clustering
        n_clusters = min(self.n_clusters, len(features), n_samples)
        logger.info(f"Running K-means with {n_clusters} clusters...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)
        
        # Select samples closest to cluster centers
        selected_indices = []
        samples_per_cluster = max(1, n_samples // n_clusters)
        
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # Distance to cluster center
            cluster_features = features[cluster_mask]
            center = kmeans.cluster_centers_[cluster_id]
            distances = np.linalg.norm(cluster_features - center, axis=1)
            
            # Select closest to center
            closest = np.argsort(distances)[:samples_per_cluster]
            selected_indices.extend(cluster_indices[closest])
        
        # If we need more samples, add random ones
        while len(selected_indices) < n_samples:
            remaining = set(range(len(features))) - set(selected_indices)
            if not remaining:
                break
            selected_indices.append(random.choice(list(remaining)))
        
        return selected_indices[:n_samples], [1.0] * len(selected_indices[:n_samples])


class HybridSampler:
    """Combine uncertainty and diversity sampling."""
    
    def __init__(self, model_path, config):
        self.uncertainty_sampler = UncertaintySampler(model_path, config)
        self.diversity_sampler = DiversitySampler(config)
        self.config = config
    
    def sample(self, frames_data, n_samples):
        """
        Hybrid sampling: first filter by uncertainty, then select diverse samples.
        """
        # Get uncertainty scores for all frames
        pool_size = min(
            self.config['active_learning']['uncertainty']['pool_size'],
            len(frames_data)
        )
        
        logger.info(f"Phase 1: Selecting top {pool_size} uncertain frames...")
        uncertain_indices, scores = self.uncertainty_sampler.sample(frames_data, pool_size)
        
        # Create subset for diversity sampling
        subset_data = [frames_data[i] for i in uncertain_indices]
        
        logger.info(f"Phase 2: Selecting {n_samples} diverse frames from uncertain pool...")
        diverse_indices, _ = self.diversity_sampler.sample(subset_data, n_samples)
        
        # Map back to original indices
        final_indices = [uncertain_indices[i] for i in diverse_indices]
        final_scores = [scores[i] for i in diverse_indices]
        
        return final_indices, final_scores


class ActiveLearningSampler:
    """Main active learning sampler class."""
    
    def __init__(self, config):
        self.config = config
        self.al_config = config['active_learning']
        
        # Initialize sampler based on strategy
        strategy = self.al_config['strategy']
        model_path = config['paths']['yolo_weights']
        
        if not Path(model_path).exists():
            logger.warning(f"Model not found at {model_path}, using yolov8n.pt")
            model_path = 'yolov8n.pt'
        
        if strategy == 'uncertainty':
            self.sampler = UncertaintySampler(model_path, config)
        elif strategy == 'diversity':
            self.sampler = DiversitySampler(config)
        elif strategy == 'hybrid':
            self.sampler = HybridSampler(model_path, config)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
        
        logger.info(f"Initialized {strategy} sampler")
    
    def sample_from_video(self, video_path, n_samples=50, sample_every=5):
        """
        Sample informative frames from a video.
        
        Args:
            video_path: Path to video file
            n_samples: Number of frames to select
            sample_every: Initial sampling rate (every Nth frame)
        
        Returns:
            List of (frame_index, frame, score) tuples
        """
        video_path = Path(video_path)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Extracting frames from {video_path.name} (every {sample_every} frames)...")
        
        # Extract candidate frames
        frames_data = []
        frame_indices = []
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % sample_every == 0:
                frames_data.append((str(video_path), frame.copy()))
                frame_indices.append(frame_idx)
            
            frame_idx += 1
        
        cap.release()
        
        logger.info(f"Extracted {len(frames_data)} candidate frames")
        
        # Sample using active learning strategy
        n_samples = min(n_samples, len(frames_data))
        selected_local_indices, scores = self.sampler.sample(frames_data, n_samples)
        
        # Map back to video frame indices
        results = []
        for local_idx, score in zip(selected_local_indices, scores):
            video_frame_idx = frame_indices[local_idx]
            _, frame = frames_data[local_idx]
            results.append((video_frame_idx, frame, score))
        
        return results
    
    def export_for_labeling(self, selected_frames, video_name, output_dir):
        """
        Export selected frames for manual labeling.
        
        Args:
            selected_frames: List of (frame_index, frame, score) tuples
            video_name: Name of source video
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        images_dir = output_dir / 'images'
        labels_dir = output_dir / 'labels'
        
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        manifest = []
        
        for frame_idx, frame, score in selected_frames:
            frame_name = f"{video_name}_frame_{frame_idx:06d}"
            
            # Save image
            img_path = images_dir / f"{frame_name}.jpg"
            cv2.imwrite(str(img_path), frame)
            
            # Create empty label file (to be filled by human annotator)
            label_path = labels_dir / f"{frame_name}.txt"
            label_path.touch()
            
            manifest.append({
                'image': str(img_path.relative_to(output_dir)),
                'label': str(label_path.relative_to(output_dir)),
                'frame_index': frame_idx,
                'uncertainty_score': float(score),
                'source_video': video_name
            })
        
        # Save manifest
        manifest_path = output_dir / f"{video_name}_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"Exported {len(selected_frames)} frames to {output_dir}")
        logger.info(f"Manifest saved to {manifest_path}")
        
        return manifest


def main():
    parser = argparse.ArgumentParser(description='Active Learning Sampler')
    parser.add_argument('--config', type=str, default='configs/pipeline_config.yaml',
                        help='Path to config file')
    parser.add_argument('--strategy', type=str, choices=['uncertainty', 'diversity', 'hybrid'],
                        help='Sampling strategy (overrides config)')
    parser.add_argument('--video', type=str, default=None,
                        help='Path to specific video')
    parser.add_argument('--n_samples', type=int, default=50,
                        help='Number of samples to select per video')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override strategy if specified
    if args.strategy:
        config['active_learning']['strategy'] = args.strategy
    
    # Output directory
    output_dir = args.output or config['paths']['active_learning_dir']
    output_dir = Path(output_dir)
    
    # Initialize sampler
    sampler = ActiveLearningSampler(config)
    
    # Get query size from config
    n_samples = args.n_samples or config['active_learning']['uncertainty']['query_size']
    
    if args.video:
        # Process single video
        video_path = Path(args.video)
        selected = sampler.sample_from_video(video_path, n_samples=n_samples)
        sampler.export_for_labeling(selected, video_path.stem, output_dir)
    else:
        # Process all videos
        video_dir = Path(config['paths']['video_dataset'])
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        
        videos = [f for f in video_dir.iterdir() if f.suffix.lower() in video_extensions]
        logger.info(f"Found {len(videos)} videos to process")
        
        all_manifests = []
        
        for video_path in videos:
            logger.info(f"\nProcessing {video_path.name}...")
            selected = sampler.sample_from_video(video_path, n_samples=n_samples)
            manifest = sampler.export_for_labeling(selected, video_path.stem, output_dir)
            all_manifests.extend(manifest)
        
        # Save combined manifest
        combined_manifest_path = output_dir / 'combined_manifest.json'
        with open(combined_manifest_path, 'w') as f:
            json.dump(all_manifests, f, indent=2)
        
        logger.info(f"\nTotal frames selected: {len(all_manifests)}")
        logger.info(f"Combined manifest: {combined_manifest_path}")
    
    logger.info(f"\n{'='*50}")
    logger.info("Active learning sampling complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("1. Review and label the selected frames in images/")
    logger.info("2. Save labels in YOLO format to labels/")
    logger.info("3. Add labeled data to training set")
    logger.info("4. Retrain model with new data")
    logger.info(f"{'='*50}")


if __name__ == '__main__':
    main()
