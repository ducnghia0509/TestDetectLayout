"""
Layout Detection Module

This module provides layout detection functionality using PaddleOCR.
It can detect various layout elements (text, table, image, title, etc.) in document images.

Output format is designed to be used by a separate sorting module for human-readable ordering.
"""
import os
import sys

# THÊM CÁC DÒNG NÀY TRƯỚC KHI IMPORT BẤT KỲ THƯ VIỆN PADDLE NÀO
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['FLAGS_use_onednn'] = '0'
os.environ['FLAGS_use_cuda'] = '0'
os.environ['FLAGS_use_xpu'] = '0'
os.environ['FLAGS_use_npu'] = '0'
os.environ['GLOG_v'] = '0'  # Giảm log

# Tắt tối ưu hóa oneDNN
os.environ['ONEDNN_VERBOSE'] = '0'
os.environ['DNNL_VERBOSE'] = '0'

# Chỉ sử dụng CPU thuần
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

print("Environment variables set for CPU-only mode")

import cv2
import numpy as np
from matplotlib import colormaps
from paddleocr import LayoutDetection
from typing import List, Dict, Optional, Tuple


class LayoutDetector:
    """
    Layout detector for document images using PaddleOCR.
    
    Attributes:
        min_confidence (float): Minimum confidence threshold for detection (default: 0.5)
        ocr (PaddleOCR): PaddleOCR instance for layout detection
    """
    
    def __init__(self, min_confidence: float = 0.5):
        """
        Initialize the LayoutDetector.
        
        Args:
            min_confidence (float): Minimum confidence threshold (0.0 to 1.0)
        """
        self.min_confidence = min_confidence
        self.layout_engine = LayoutDetection(model_name="PP-DocLayout_plus-L")
    
    def detect_layout(self, image_path: str, min_confidence: Optional[float] = None) -> List[Dict]:
        """
        Detect layout regions in a document image.
        
        Args:q
            image_path (str): Path to the image file
            min_confidence (float, optional): Override default min_confidence for this detection
            
        Returns:
            List[Dict]: List of detected regions with full information for sorting:
                - label (str): Type of region (text, table, figure, title, etc.)
                - score (float): Confidence score
                - bbox (tuple): Bounding box coordinates (x1, y1, x2, y2)
                - center (tuple): Center point (center_x, center_y)
                - area (float): Area of the region
                - width (float): Width of the region
                - height (float): Height of the region
        """
        confidence_threshold = min_confidence if min_confidence is not None else self.min_confidence
        
        # Perform layout detection
        layout_result = self.layout_engine.predict(image_path, batch_size=1, layout_nms=True)
        
        if not layout_result or not layout_result[0]:
            return []
        
        regions = []
        
        for box in layout_result[0]['boxes']:
            label = box['label']
            score = float(box['score'])
            
            # Filter by confidence
            if score < confidence_threshold:
                continue
            
            # Get coordinates [x1, y1, x2, y2]
            coords = box['coordinate']
            x1, y1, x2, y2 = coords
            
            # Calculate additional metrics
            width = x2 - x1
            height = y2 - y1
            area = width * height
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            region = {
                'label': label,
                'score': score,
                'bbox': (x1, y1, x2, y2),
                'center': (center_x, center_y),
                'area': area,
                'width': width,
                'height': height
            }
            
            regions.append(region)
        
        # Sort by vertical position (top to bottom) then horizontal (left to right)
        regions = sorted(regions, key=lambda x: (x['center'][1], x['center'][0]))
        
        return regions
    
    def get_layout_summary(self, image_path: str, min_confidence: Optional[float] = None) -> Dict:
        """
        Get a summary of the layout detection results.
        
        Args:
            image_path (str): Path to the image file
            min_confidence (float, optional): Override default min_confidence
            
        Returns:
            Dict: Summary containing:
                - total_regions (int): Total number of detected regions
                - regions (List[Dict]): All detected regions
                - labels (Dict): Count of each label type
                - average_confidence (float): Average confidence score
        """
        regions = self.detect_layout(image_path, min_confidence)
        
        if not regions:
            return {
                'total_regions': 0,
                'regions': [],
                'labels': {},
                'average_confidence': 0.0
            }
        
        # Count labels
        label_counts = {}
        total_score = 0.0
        
        for region in regions:
            label = region['label']
            label_counts[label] = label_counts.get(label, 0) + 1
            total_score += region['score']
        
        return {
            'total_regions': len(regions),
            'regions': regions,
            'labels': label_counts,
            'average_confidence': total_score / len(regions) if regions else 0.0
        }


def visualize_layout(image_path: str, regions: List[Dict], output_path: Optional[str] = None) -> np.ndarray:
    """
    Visualize detected layout regions on the image.
    
    Args:
        image_path (str): Path to the original image
        regions (List[Dict]): List of detected regions from detect_layout()
        output_path (str, optional): Path to save the visualized image
        
    Returns:
        np.ndarray: Image with drawn layout regions
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    img_plot = img.copy()
    
    # Get all unique labels
    labels = list(set(region['label'] for region in regions))
    
    # Generate colors dynamically from colormap
    cmap = colormaps.get_cmap('tab20')
    color_map = {}
    for i, label in enumerate(labels):
        rgba = cmap(i % 20)
        # Convert to BGR (0-255) for OpenCV
        color_map[label] = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))
    
    # Draw each region
    for idx, region in enumerate(regions):
        label = region['label']
        score = region['score']
        x1, y1, x2, y2 = [int(c) for c in region['bbox']]
        
        color = color_map.get(label, (0, 255, 0))
        
        # Draw rectangle
        cv2.rectangle(img_plot, (x1, y1), (x2, y2), color, 2)
        
        # Draw label and score
        text = f"{label} ({score:.2f})"
        cv2.putText(img_plot, text, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw region number
        cv2.putText(img_plot, str(idx+1), (x1+5, y1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Save if output path is provided
    if output_path:
        cv2.imwrite(output_path, img_plot)
    
    return img_plot


# Convenience function for quick use
def detect_and_visualize(image_path: str, min_confidence: float = 0.5, 
                        output_path: Optional[str] = None) -> Tuple[List[Dict], np.ndarray]:
    """
    Detect layout and visualize in one step.
    
    Args:
        image_path (str): Path to the image file
        min_confidence (float): Minimum confidence threshold
        output_path (str, optional): Path to save the visualized image
        
    Returns:
        Tuple[List[Dict], np.ndarray]: (regions, visualized_image)
    """
    detector = LayoutDetector(min_confidence=min_confidence)
    regions = detector.detect_layout(image_path)
    img_plot = visualize_layout(image_path, regions, output_path)
    
    return regions, img_plot
