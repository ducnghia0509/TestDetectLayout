"""
Test script for Layout Sorting Module

Demonstrates the sorting algorithm with visual output and validation.
"""

import os
import sys
import json
import cv2
from sort import LayoutSorter, Region, ColumnDetector, ReadingOrderGraph


def visualize_reading_order(input_json: str, output_json: str):
    """
    Visualize the reading order comparison.
    
    Args:
        input_json: Original layout.json
        output_json: Sorted sorted_layout.json
    """
    print("=" * 80)
    print("READING ORDER VISUALIZATION")
    print("=" * 80 + "\n")
    
    # Load both files
    with open(input_json, 'r', encoding='utf-8') as f:
        original = json.load(f)
    
    with open(output_json, 'r', encoding='utf-8') as f:
        sorted_data = json.load(f)
    
    print(f"Image: {original['image_path']}")
    print(f"Total regions: {original['total_regions']}\n")
    
    print("BEFORE SORTING (by detection order):")
    print("-" * 80)
    for idx, region in enumerate(original['regions'], 1):
        bbox = region['bbox']
        print(f"{idx:2d}. {region['label']:10s} | "
              f"pos: ({bbox[0]:6.1f}, {bbox[1]:6.1f}) | "
              f"score: {region['score']:.3f}")
    
    print("\n" + "=" * 80)
    print("AFTER SORTING (reading order):")
    print("-" * 80)
    for region in sorted_data['reading_order']:
        bbox = region['bbox']
        print(f"{region['reading_order']:2d}. {region['label']:10s} | "
              f"pos: ({bbox[0]:6.1f}, {bbox[1]:6.1f}) | "
              f"orig idx: {region['original_index']:2d} | "
              f"score: {region['score']:.3f}")
    
    print()


def visualize_sorted_image(input_json: str, output_json: str, output_image: str = None):
    """
    Draw sorted reading order on the original image and save it.
    """
    with open(input_json, 'r', encoding='utf-8') as f:
        original = json.load(f)
    with open(output_json, 'r', encoding='utf-8') as f:
        sorted_data = json.load(f)

    image_path = original.get('image_path')
    if not image_path or not os.path.exists(image_path):
        print(f"Image not found for visualization: {image_path}")
        return None

    img = cv2.imread(image_path)
    if img is None:
        print(f"Cannot read image: {image_path}")
        return None

    def color_from_label(label: str):
        h = abs(hash(label)) % 0xFFFFFF
        b = (h & 0xFF)
        g = (h >> 8) & 0xFF
        r = (h >> 16) & 0xFF
        return (max(50, b), max(50, g), max(50, r))

    for region in sorted_data['reading_order']:
        bbox = region['bbox']
        order = region['reading_order']
        label = region['label']
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = color_from_label(label)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{order}:{label}"
        cv2.putText(img, text, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if output_image is None:
        output_image = os.path.join(os.path.dirname(output_json), "sorted_order.jpg")

    cv2.imwrite(output_image, img)
    print(f"Saved sorted order image: {output_image}")
    return output_image


def test_column_detection(json_path: str):
    """Test column detection algorithm."""
    print("=" * 80)
    print("COLUMN DETECTION TEST")
    print("=" * 80 + "\n")
    
    sorter = LayoutSorter()
    regions = sorter.load_layout_json(json_path)
    
    detector = ColumnDetector(margin_threshold=50)
    columns = detector.detect_columns(regions)
    
    print(f"Detected {len(columns)} column(s)\n")
    
    for col_idx, column in enumerate(columns, 1):
        print(f"Column {col_idx}: {len(column)} region(s)")
        print(f"  X range: {min(r.x1 for r in column):.1f} - {max(r.x2 for r in column):.1f}")
        print(f"  Y range: {min(r.y1 for r in column):.1f} - {max(r.y2 for r in column):.1f}")
        print(f"  Regions: {', '.join(r.label for r in column)}")
        print()


def test_graph_construction(json_path: str):
    """Test graph construction and topological sort."""
    print("=" * 80)
    print("GRAPH CONSTRUCTION TEST")
    print("=" * 80 + "\n")
    
    sorter = LayoutSorter()
    regions = sorter.load_layout_json(json_path)
    
    graph = ReadingOrderGraph(regions)
    graph.build_heuristic_edges()
    
    print(f"Graph statistics:")
    print(f"  Nodes: {len(regions)}")
    
    total_edges = sum(len(neighbors) for neighbors in graph.graph.values())
    print(f"  Edges: {total_edges}")
    
    print(f"\nEdge details:")
    for from_idx, neighbors in graph.graph.items():
        if neighbors:
            from_region = regions[from_idx]
            print(f"  {from_idx} ({from_region.label}) → {neighbors}")
    
    print(f"\nIn-degree distribution:")
    for idx, in_deg in graph.in_degree.items():
        region = regions[idx]
        print(f"  Region {idx} ({region.label}): {in_deg} incoming edges")
    
    print(f"\nTopological sort result:")
    sorted_indices = graph.topological_sort()
    print(f"  Order: {sorted_indices}")
    print()


def test_single_file(input_json: str):
    """Full test on a single file."""
    print("\n" + "=" * 80)
    print("SINGLE FILE TEST")
    print("=" * 80 + "\n")
    
    print(f"Input: {input_json}\n")
    
    # Create output path
    input_dir = os.path.dirname(input_json)
    output_json = os.path.join(input_dir, "sorted_layout.json")
    
    # Sort
    sorter = LayoutSorter()
    sorter.sort_json_file(input_json, output_json)
    
    print()
    
    # Visualize
    visualize_reading_order(input_json, output_json)
    visualize_sorted_image(input_json, output_json, os.path.join(input_dir, "sorted_order.jpg"))
    
    # Column detection
    test_column_detection(input_json)
    
    # Graph construction
    test_graph_construction(input_json)


def test_batch():
    """Test batch processing."""
    print("\n" + "=" * 80)
    print("BATCH PROCESSING TEST")
    print("=" * 80 + "\n")
    
    input_folder = "../layout_detect/output"
    output_folder = "./test_output"
    
    if not os.path.exists(input_folder):
        print(f"Input folder not found: {input_folder}")
        print("Please run layout detection first:")
        print("  cd ../layout_detect")
        print("  python test_layout.py ../image")
        return
    
    from sort import batch_sort_folder
    batch_sort_folder(input_folder, output_folder)
    
    print(f"\nTest output saved to: {output_folder}")


def compare_orders(json_path: str):
    """Compare different sorting strategies."""
    print("=" * 80)
    print("SORTING STRATEGY COMPARISON")
    print("=" * 80 + "\n")
    
    sorter = LayoutSorter()
    regions = sorter.load_layout_json(json_path)
    
    print(f"Testing with {len(regions)} regions\n")
    
    # Strategy 1: Simple top-to-bottom, left-to-right
    simple_sorted = sorted(regions, key=lambda r: (r.center_y, r.center_x))
    
    # Strategy 2: Graph-based (our method)
    graph_sorted = sorter.sort_regions(regions)
    
    print("Strategy 1 (Simple Y-X sort):")
    for i, r in enumerate(simple_sorted, 1):
        print(f"  {i:2d}. {r.label:10s} at ({r.center_x:6.1f}, {r.center_y:6.1f})")
    
    print("\nStrategy 2 (Heuristic + Graph):")
    for i, r in enumerate(graph_sorted, 1):
        print(f"  {i:2d}. {r.label:10s} at ({r.center_x:6.1f}, {r.center_y:6.1f})")
    
    # Check if different
    simple_order = [r.index for r in simple_sorted]
    graph_order = [r.index for r in graph_sorted]
    
    if simple_order == graph_order:
        print("\n✓ Both strategies produced same order")
    else:
        print("\n⚠ Strategies produced different orders")
        print(f"  Simple: {simple_order}")
        print(f"  Graph:  {graph_order}")
    
    print()


def main():
    """Main test function."""
    print("\n" + "=" * 80)
    print("LAYOUT SORTING MODULE - TEST SUITE")
    print("=" * 80 + "\n")
    
    if len(sys.argv) > 1:
        # Test specific file
        json_path = sys.argv[1]
        
        if not os.path.exists(json_path):
            print(f"ERROR: File not found: {json_path}")
            return
        
        test_single_file(json_path)
        compare_orders(json_path)
    else:
        # Test batch mode
        test_batch()


if __name__ == "__main__":
    main()
