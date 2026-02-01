#!/usr/bin/env python3
"""
Generate Silver Labels from Unlabeled Videos
=============================================
Uses weak supervision (multiple labeling functions) to generate
pseudo-labels for unlabeled video frames.

Labeling Functions:
1. YOLOv8 detector (pre-trained)
2. Motion detector (frame differencing)
3. Density estimator (pixel intensity heuristics)

Usage:
    python scripts/generate_silver_labels.py --config configs/pipeline_config.yaml
    python scripts/generate_silver_labels.py --config configs/pipeline_config.yaml --video path/to/video.mp4
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from collections import Counter

import yaml
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from tqdm import tqdm
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LabelingFunction:
    """Base class for labeling functions."""
    
    def __init__(self, name, weight=1.0):
        self.name = name
        self.weight = weight
    
    def __call__(self, frame, prev_frame=None):
        """
        Returns list of bounding boxes: [[x_center, y_center, width, height], ...]
        Coordinates are normalized (0-1).
        Returns empty list if no detections.
        Returns None if abstaining (uncertain).
        """
        raise NotImplementedError


class YOLOLabelingFunction(LabelingFunction):
    """Use pre-trained YOLO model for detection."""
    
    def __init__(self, model_path, confidence=0.3, weight=1.0):
        super().__init__('yolo_detector', weight)
        self.model = YOLO(model_path)
        self.confidence = confidence
    
    def __call__(self, frame, prev_frame=None):
        results = self.model(frame, verbose=False, conf=self.confidence)
        
        boxes = []
        h, w = frame.shape[:2]
        
        for result in results:
            for box in result.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Convert to YOLO format (normalized x_center, y_center, width, height)
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                box_width = (x2 - x1) / w
                box_height = (y2 - y1) / h
                
                boxes.append([x_center, y_center, box_width, box_height, float(box.conf[0])])
        
        return boxes if boxes else []


class MotionLabelingFunction(LabelingFunction):
    """Detect motion regions using frame differencing."""
    
    def __init__(self, threshold=25, min_area=500, weight=0.5):
        super().__init__('motion_detector', weight)
        self.threshold = threshold
        self.min_area = min_area
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=100, varThreshold=50, detectShadows=False
        )
    
    def __call__(self, frame, prev_frame=None):
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Threshold and clean up
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        h, w = frame.shape[:2]
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            
            x, y, bw, bh = cv2.boundingRect(contour)
            
            # Filter by aspect ratio (people are typically taller than wide)
            aspect_ratio = bh / (bw + 1e-6)
            if aspect_ratio < 0.5 or aspect_ratio > 5.0:
                continue
            
            # Normalize coordinates
            x_center = (x + bw / 2) / w
            y_center = (y + bh / 2) / h
            box_width = bw / w
            box_height = bh / h
            
            # Confidence based on area
            conf = min(1.0, area / 10000)
            
            boxes.append([x_center, y_center, box_width, box_height, conf])
        
        return boxes if boxes else []


class DensityLabelingFunction(LabelingFunction):
    """Estimate crowd density using HOG-like features."""
    
    def __init__(self, grid_size=8, threshold=0.3, weight=0.3):
        super().__init__('density_estimator', weight)
        self.grid_size = grid_size
        self.threshold = threshold
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    
    def __call__(self, frame, prev_frame=None):
        # Resize for faster processing
        scale = 0.5
        small_frame = cv2.resize(frame, None, fx=scale, fy=scale)
        
        # Detect people using HOG
        rects, weights = self.hog.detectMultiScale(
            small_frame,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )
        
        boxes = []
        h, w = frame.shape[:2]
        
        for (x, y, bw, bh), weight in zip(rects, weights):
            # Scale back to original size
            x, y, bw, bh = int(x/scale), int(y/scale), int(bw/scale), int(bh/scale)
            
            # Normalize
            x_center = (x + bw / 2) / w
            y_center = (y + bh / 2) / h
            box_width = bw / w
            box_height = bh / h
            
            boxes.append([x_center, y_center, box_width, box_height, float(weight)])
        
        return boxes if boxes else []


class SilverLabelGenerator:
    """Combine multiple labeling functions to generate silver labels."""
    
    def __init__(self, config):
        self.config = config
        self.labeling_functions = []
        self.silver_config = config['silver_labeling']
        
        # Initialize labeling functions based on config
        self._setup_labeling_functions()
    
    def _setup_labeling_functions(self):
        """Initialize labeling functions from config."""
        lf_configs = self.silver_config['labeling_functions']
        
        for lf_config in lf_configs:
            name = lf_config['name']
            weight = lf_config['weight']
            
            if name == 'yolo_detector':
                yolo_path = self.config['paths']['yolo_weights']
                if Path(yolo_path).exists():
                    self.labeling_functions.append(
                        YOLOLabelingFunction(yolo_path, weight=weight)
                    )
                else:
                    logger.warning(f"YOLO weights not found at {yolo_path}, using yolov8n.pt")
                    self.labeling_functions.append(
                        YOLOLabelingFunction('yolov8n.pt', weight=weight)
                    )
            
            elif name == 'motion_detector':
                self.labeling_functions.append(
                    MotionLabelingFunction(
                        min_area=self.silver_config['min_motion_threshold'],
                        weight=weight
                    )
                )
            
            elif name == 'density_estimator':
                self.labeling_functions.append(
                    DensityLabelingFunction(weight=weight)
                )
        
        logger.info(f"Initialized {len(self.labeling_functions)} labeling functions")
    
    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes in [x_center, y_center, w, h] format."""
        # Convert to [x1, y1, x2, y2]
        def to_corners(box):
            x, y, w, h = box[:4]
            return [x - w/2, y - h/2, x + w/2, y + h/2]
        
        b1 = to_corners(box1)
        b2 = to_corners(box2)
        
        # Intersection
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Union
        b1_area = (b1[2] - b1[0]) * (b1[3] - b1[1])
        b2_area = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union_area = b1_area + b2_area - inter_area
        
        return inter_area / (union_area + 1e-6)
    
    def _merge_boxes(self, all_boxes, iou_threshold=0.5):
        """
        Merge overlapping boxes from different labeling functions.
        Uses weighted voting based on LF confidence.
        """
        if not all_boxes:
            return []
        
        # Flatten all boxes with their source weights
        flat_boxes = []
        for lf_idx, (boxes, weight) in enumerate(all_boxes):
            for box in boxes:
                flat_boxes.append({
                    'box': box[:4],
                    'conf': box[4] if len(box) > 4 else 0.5,
                    'lf_weight': weight,
                    'lf_idx': lf_idx
                })
        
        if not flat_boxes:
            return []
        
        # Sort by combined confidence
        flat_boxes.sort(key=lambda x: x['conf'] * x['lf_weight'], reverse=True)
        
        # NMS-style merging
        merged = []
        used = [False] * len(flat_boxes)
        
        for i, box_info in enumerate(flat_boxes):
            if used[i]:
                continue
            
            cluster = [box_info]
            used[i] = True
            
            for j in range(i + 1, len(flat_boxes)):
                if used[j]:
                    continue
                
                iou = self._compute_iou(box_info['box'], flat_boxes[j]['box'])
                if iou > iou_threshold:
                    cluster.append(flat_boxes[j])
                    used[j] = True
            
            # Check if enough LFs agree (based on min_agreement)
            unique_lfs = len(set(b['lf_idx'] for b in cluster))
            
            if unique_lfs >= self.silver_config['min_agreement']:
                # Weighted average of box coordinates
                total_weight = sum(b['conf'] * b['lf_weight'] for b in cluster)
                avg_box = [0, 0, 0, 0]
                
                for b in cluster:
                    w = (b['conf'] * b['lf_weight']) / total_weight
                    for k in range(4):
                        avg_box[k] += b['box'][k] * w
                
                avg_conf = total_weight / len(cluster)
                merged.append(avg_box + [avg_conf])
        
        return merged
    
    def generate_labels_for_frame(self, frame, prev_frame=None):
        """Generate silver labels for a single frame."""
        all_boxes = []
        
        for lf in self.labeling_functions:
            try:
                boxes = lf(frame, prev_frame)
                if boxes is not None:
                    all_boxes.append((boxes, lf.weight))
            except Exception as e:
                logger.warning(f"LF {lf.name} failed: {e}")
        
        # Merge boxes from different LFs
        merged_boxes = self._merge_boxes(all_boxes)
        
        # Filter by confidence threshold
        conf_threshold = self.silver_config['confidence_threshold']
        filtered_boxes = [b for b in merged_boxes if b[4] >= conf_threshold]
        
        return filtered_boxes
    
    def process_video(self, video_path, output_dir):
        """Process entire video and generate silver labels."""
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        
        # Create output directories
        images_dir = output_dir / 'images'
        labels_dir = output_dir / 'labels'
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        sample_rate = self.silver_config['frame_sample_rate']
        
        logger.info(f"Processing video: {video_path.name}")
        logger.info(f"  Total frames: {total_frames}, FPS: {fps:.1f}")
        logger.info(f"  Sampling every {sample_rate} frames")
        
        frame_idx = 0
        saved_count = 0
        prev_frame = None
        stats = {'total_detections': 0, 'frames_with_people': 0}
        
        pbar = tqdm(total=total_frames // sample_rate, desc=f"Processing {video_path.name}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample frames
            if frame_idx % sample_rate == 0:
                # Generate silver labels
                boxes = self.generate_labels_for_frame(frame, prev_frame)
                
                # Save frame and labels
                frame_name = f"{video_path.stem}_frame_{frame_idx:06d}"
                
                # Save image
                cv2.imwrite(str(images_dir / f"{frame_name}.jpg"), frame)
                
                # Save labels in YOLO format
                with open(labels_dir / f"{frame_name}.txt", 'w') as f:
                    for box in boxes:
                        # class_id x_center y_center width height
                        f.write(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
                
                stats['total_detections'] += len(boxes)
                if boxes:
                    stats['frames_with_people'] += 1
                
                saved_count += 1
                pbar.update(1)
            
            prev_frame = frame.copy()
            frame_idx += 1
        
        cap.release()
        pbar.close()
        
        logger.info(f"Saved {saved_count} frames with silver labels")
        logger.info(f"  Total detections: {stats['total_detections']}")
        logger.info(f"  Frames with people: {stats['frames_with_people']}")
        
        # Save stats
        stats_path = output_dir / f"{video_path.stem}_stats.json"
        with open(stats_path, 'w') as f:
            json.dump({
                'video': video_path.name,
                'total_frames': total_frames,
                'sampled_frames': saved_count,
                'sample_rate': sample_rate,
                **stats
            }, f, indent=2)
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='Generate Silver Labels')
    parser.add_argument('--config', type=str, default='configs/pipeline_config.yaml',
                        help='Path to config file')
    parser.add_argument('--video', type=str, default=None,
                        help='Path to specific video (if not provided, process all videos)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (overrides config)')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Output directory
    output_dir = args.output or config['paths']['silver_labels_dir']
    output_dir = Path(output_dir)
    
    # Initialize generator
    generator = SilverLabelGenerator(config)
    
    if args.video:
        # Process single video
        generator.process_video(args.video, output_dir)
    else:
        # Process all videos in dataset
        video_dir = Path(config['paths']['video_dataset'])
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        
        videos = [f for f in video_dir.iterdir() if f.suffix.lower() in video_extensions]
        logger.info(f"Found {len(videos)} videos to process")
        
        for video_path in videos:
            video_output = output_dir / video_path.stem
            generator.process_video(video_path, video_output)
    
    logger.info(f"\nSilver labels saved to: {output_dir}")
    logger.info("Review and refine labels before training!")


if __name__ == '__main__':
    main()
