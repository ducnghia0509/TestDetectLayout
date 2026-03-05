"""
Test script for Layout Detection Module

This script demonstrates how to use the layout detection module
and provides visualization capabilities.
"""

import os
import sys
import cv2
import json
from detect import LayoutDetector, visualize_layout, detect_and_visualize


def test_basic_detection(image_path: str):
    """Test basic layout detection."""
    print("=" * 80)
    print("TEST 1: Basic Layout Detection")
    print("=" * 80)
    
    detector = LayoutDetector(min_confidence=0.5)
    regions = detector.detect_layout(image_path)
    
    print(f"\nImage: {image_path}")
    print(f"Total regions detected: {len(regions)}\n")
    
    for idx, region in enumerate(regions, 1):
        print(f"Region {idx}:")
        print(f"  Label: {region['label']}")
        print(f"  Confidence: {region['score']:.3f}")
        print(f"  BBox: {region['bbox']}")
        print(f"  Center: ({region['center'][0]:.1f}, {region['center'][1]:.1f})")
        print(f"  Size: {region['width']:.1f} x {region['height']:.1f} (area: {region['area']:.1f})")
        print()
    
    return regions


def test_layout_summary(image_path: str):
    """Test layout summary functionality."""
    print("=" * 80)
    print("TEST 2: Layout Summary")
    print("=" * 80)
    
    detector = LayoutDetector(min_confidence=0.5)
    summary = detector.get_layout_summary(image_path)
    
    print(f"\nImage: {image_path}")
    print(f"Total regions: {summary['total_regions']}")
    print(f"Average confidence: {summary['average_confidence']:.3f}")
    print(f"\nLabel distribution:")
    for label, count in summary['labels'].items():
        print(f"  {label}: {count}")
    print()
    
    return summary


def test_visualization(image_path: str, output_dir: str = "output"):
    """Test visualization functionality."""
    print("=" * 80)
    print("TEST 3: Visualization")
    print("=" * 80)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get base filename without extension
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_annotated.jpg")
    
    # Detect and visualize
    regions, img_plot = detect_and_visualize(
        image_path, 
        min_confidence=0.5, 
        output_path=output_path
    )
    
    print(f"\nVisualized image saved to: {output_path}")
    print(f"Detected {len(regions)} regions")
    
    # Display image (optional, comment out if running headless)
    try:
        cv2.imshow("Layout Detection", img_plot)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        print("Display window not available (headless environment)")
    
    return regions, img_plot


def test_different_confidence_levels(image_path: str):
    """Test detection with different confidence thresholds."""
    print("=" * 80)
    print("TEST 4: Different Confidence Levels")
    print("=" * 80)
    
    detector = LayoutDetector()
    
    thresholds = [0.3, 0.5, 0.7, 0.9]
    
    print(f"\nImage: {image_path}\n")
    
    for threshold in thresholds:
        regions = detector.detect_layout(image_path, min_confidence=threshold)
        avg_score = sum(r['score'] for r in regions) / len(regions) if regions else 0
        print(f"Confidence >= {threshold}: {len(regions)} regions (avg: {avg_score:.3f})")
    
    print()


def export_results_to_json(image_path: str, output_dir: str = "output"):
    """Export detection results to JSON for further processing."""
    print("=" * 80)
    print("TEST 5: Export to JSON")
    print("=" * 80)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    detector = LayoutDetector(min_confidence=0.5)
    summary = detector.get_layout_summary(image_path)
    
    # Convert tuple to list for JSON serialization
    serializable_summary = {
        'image_path': image_path,
        'total_regions': summary['total_regions'],
        'labels': summary['labels'],
        'average_confidence': float(summary['average_confidence']),
        'regions': []
    }
    
    for region in summary['regions']:
        serializable_region = {
            'label': str(region['label']),
            'score': float(region['score']),
            'bbox': [float(x) for x in region['bbox']],
            'center': [float(x) for x in region['center']],
            'area': float(region['area']),
            'width': float(region['width']),
            'height': float(region['height'])
        }
        serializable_summary['regions'].append(serializable_region)
    
    # Get base filename without extension
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    json_path = os.path.join(output_dir, f"{base_name}_layout.json")
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_summary, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults exported to: {json_path}")
    print(f"Total regions: {summary['total_regions']}")
    print()
    
    return json_path


def batch_process_images(image_folder: str, output_dir: str = "output", min_confidence: float = 0.5):
    """
    Process multiple images in a folder.
    
    Args:
        image_folder (str): Path to folder containing images
        output_dir (str): Output directory for results
        min_confidence (float): Minimum confidence threshold
    """
    print("\n" + "=" * 80)
    print("BATCH PROCESSING MODE - Multiple Images")
    print("=" * 80 + "\n")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported image extensions
    supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
    
    # Get all image files
    image_files = []
    for root, dirs, files in os.walk(image_folder):
        for file in files:
            if file.lower().endswith(supported_extensions):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"No image files found in: {image_folder}")
        return
    
    print(f"Found {len(image_files)} image(s) to process\n")
    
    detector = LayoutDetector(min_confidence=min_confidence)
    all_results = []
    
    for idx, image_path in enumerate(image_files, 1):
        print("=" * 80)
        print(f"Processing Image {idx}/{len(image_files)}")
        print("=" * 80)
        
        try:
            print(f"Image: {image_path}")
            
            # Detect layout
            regions = detector.detect_layout(image_path)
            print(f"Total regions detected: {len(regions)}\n")
            
            # Create subfolder for this image
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            image_output_dir = os.path.join(output_dir, base_name)
            os.makedirs(image_output_dir, exist_ok=True)
            
            # Visualize and save
            annotated_path = os.path.join(image_output_dir, "annotated.jpg")
            regions, img_plot = detect_and_visualize(
                image_path,
                min_confidence=min_confidence,
                output_path=annotated_path
            )
            print(f"Saved annotated image: {annotated_path}")
            
            # Export to JSON
            summary = detector.get_layout_summary(image_path, min_confidence)
            serializable_summary = {
                'image_path': image_path,
                'total_regions': summary['total_regions'],
                'labels': summary['labels'],
                'average_confidence': float(summary['average_confidence']),
                'regions': []
            }
            
            for region in summary['regions']:
                serializable_region = {
                    'label': str(region['label']),
                    'score': float(region['score']),
                    'bbox': [float(x) for x in region['bbox']],
                    'center': [float(x) for x in region['center']],
                    'area': float(region['area']),
                    'width': float(region['width']),
                    'height': float(region['height'])
                }
                serializable_summary['regions'].append(serializable_region)
            
            json_path = os.path.join(image_output_dir, "layout.json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_summary, f, indent=2, ensure_ascii=False)
            print(f"Saved JSON data: {json_path}")
            print(f"Output folder: {image_output_dir}")
            
            all_results.append({
                'image': image_path,
                'output_folder': image_output_dir,
                'regions': len(regions),
                'labels': summary['labels'],
                'avg_confidence': float(summary['average_confidence'])
            })
            
            print()
            
        except Exception as e:
            print(f"ERROR processing {image_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            print()
    
    # Print summary report
    print("=" * 80)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 80 + "\n")
    
    for idx, result in enumerate(all_results, 1):
        print(f"{idx}. {os.path.basename(result['image'])}")
        print(f"   Regions: {result['regions']}")
        print(f"   Avg Confidence: {result['avg_confidence']:.3f}")
        print(f"   Labels: {result['labels']}")
        print()
    
    # Save overall report
    report = {
        'total_images': len(image_files),
        'total_results': len(all_results),
        'results': all_results
    }
    
    report_path = os.path.join(output_dir, "batch_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved batch report: {report_path}\n")


def main():
    """Main test function - always batch process images from a folder."""
    print("\n" + "=" * 80)
    print("LAYOUT DETECTION MODULE - BATCH PROCESSOR")
    print("=" * 80 + "\n")
    
    # Get image folder from command line argument or use default
    if len(sys.argv) > 1:
        image_folder = sys.argv[1]
    else:
        # Default to ../image folder
        image_folder = "../image"
    
    if not os.path.exists(image_folder):
        print(f"ERROR: Folder not found: {image_folder}")
        print("\nUsage:")
        print("  python test_layout.py <folder_path> [output_dir] [min_confidence]")
        print("\nExample:")
        print("  python test_layout.py ../image")
        print("  python test_layout.py ../image ../output 0.5")
        return
    
    # Get output directory (optional)
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    else:
        output_dir = "../output"
    
    # Get min_confidence (optional)
    if len(sys.argv) > 3:
        try:
            min_confidence = float(sys.argv[3])
        except:
            min_confidence = 0.5
    else:
        min_confidence = 0.5
    
    print(f"Image folder: {image_folder}")
    print(f"Output directory: {output_dir}")
    print(f"Min confidence: {min_confidence}\n")
    
    # Process all images in folder
    batch_process_images(image_folder, output_dir, min_confidence)


if __name__ == "__main__":
    main()
