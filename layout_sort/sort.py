"""
Layout Sorting Module

This module sorts detected layout regions into human-readable order using
heuristic-based analysis and graph-based topological sorting.

Input: JSON output from detect.py containing layout regions
Output: Sorted regions in reading order
"""

import os
import sys
import json
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class Region:
    """Represents a layout region with spatial information."""
    index: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float
    area: float
    width: float
    height: float
    
    @classmethod
    def from_dict(cls, data: Dict, index: int):
        """Create Region from JSON dict."""
        bbox = data['bbox']
        center = data['center']
        return cls(
            index=index,
            label=data['label'],
            score=data['score'],
            x1=bbox[0],
            y1=bbox[1],
            x2=bbox[2],
            y2=bbox[3],
            center_x=center[0],
            center_y=center[1],
            area=data['area'],
            width=data['width'],
            height=data['height']
        )
    
    def overlaps_horizontally(self, other: 'Region', threshold: float = 0.5) -> bool:
        """Check if two regions overlap horizontally."""
        overlap = min(self.x2, other.x2) - max(self.x1, other.x1)
        min_width = min(self.width, other.width)
        return overlap > threshold * min_width
    
    def is_above(self, other: 'Region', margin: float = 10) -> bool:
        """Check if this region is above another."""
        return self.y2 <= other.y1 + margin
    
    def is_left_of(self, other: 'Region', margin: float = 10) -> bool:
        """Check if this region is to the left of another."""
        return self.x2 <= other.x1 + margin
    
    def vertical_distance(self, other: 'Region') -> float:
        """Calculate vertical distance between regions."""
        if self.y2 < other.y1:
            return other.y1 - self.y2
        elif other.y2 < self.y1:
            return self.y1 - other.y2
        return 0  # Overlapping vertically
    
    def horizontal_distance(self, other: 'Region') -> float:
        """Calculate horizontal distance between regions."""
        if self.x2 < other.x1:
            return other.x1 - self.x2
        elif other.x2 < self.x1:
            return self.x1 - other.x2
        return 0  # Overlapping horizontally


class ColumnDetector:
    """Detects column layout in the document."""
    
    def __init__(self, margin_threshold: float = 50):
        self.margin_threshold = margin_threshold
    
    def detect_columns(self, regions: List[Region]) -> List[List[Region]]:
        """
        Detect columns and group regions into columns.
        
        Returns:
            List of columns, each containing regions
        """
        if not regions:
            return []
        
        # Sort by x position
        sorted_regions = sorted(regions, key=lambda r: r.x1)
        
        columns = []
        current_column = [sorted_regions[0]]
        
        for region in sorted_regions[1:]:
            # Check if this region starts a new column
            prev_region = current_column[-1]
            
            if region.x1 - prev_region.x2 > self.margin_threshold:
                # New column
                columns.append(current_column)
                current_column = [region]
            else:
                current_column.append(region)
        
        if current_column:
            columns.append(current_column)
        
        # Sort each column by vertical position
        for col in columns:
            col.sort(key=lambda r: r.y1)
        
        return columns


class ReadingOrderGraph:
    """Graph structure for determining reading order."""
    
    def __init__(self, regions: List[Region]):
        self.regions = regions
        self.graph = defaultdict(list)  # adjacency list
        self.in_degree = defaultdict(int)
        
        # Initialize in-degree
        for idx in range(len(regions)):
            self.in_degree[idx] = 0
    
    def add_edge(self, from_idx: int, to_idx: int):
        """Add directed edge: from_idx should be read before to_idx."""
        self.graph[from_idx].append(to_idx)
        self.in_degree[to_idx] += 1
    
    def build_heuristic_edges(self):
        """Build edges based on spatial heuristics."""
        n = len(self.regions)
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                
                r1, r2 = self.regions[i], self.regions[j]
                
                # Heuristic 1: If r1 is clearly above r2
                if r1.is_above(r2, margin=20):
                    # Check if they overlap horizontally
                    if r1.overlaps_horizontally(r2, threshold=0.3):
                        self.add_edge(i, j)
                
                # Heuristic 2: Same row, r1 is left of r2
                elif abs(r1.center_y - r2.center_y) < min(r1.height, r2.height) * 0.5:
                    if r1.is_left_of(r2, margin=20):
                        self.add_edge(i, j)
                
                # Heuristic 3: Column-based reading
                # If r1 and r2 are in similar x-range and r1 is above
                elif (abs(r1.center_x - r2.center_x) < 50 and 
                      r1.center_y < r2.center_y):
                    self.add_edge(i, j)
    
    def topological_sort(self) -> List[int]:
        """
        Perform topological sort using Kahn's algorithm.
        
        Returns:
            List of region indices in reading order
        """
        # Copy in-degree
        in_deg = dict(self.in_degree)
        
        # Queue of nodes with no incoming edges
        queue = deque([idx for idx in range(len(self.regions)) if in_deg[idx] == 0])
        
        result = []
        
        while queue:
            # For nodes with same in-degree, sort by position
            if len(queue) > 1:
                queue = deque(sorted(queue, key=lambda idx: (
                    self.regions[idx].center_y,
                    self.regions[idx].center_x
                )))
            
            node = queue.popleft()
            result.append(node)
            
            # Reduce in-degree of neighbors
            for neighbor in self.graph[node]:
                in_deg[neighbor] -= 1
                if in_deg[neighbor] == 0:
                    queue.append(neighbor)
        
        # If there's a cycle or disconnected nodes, add remaining by position
        if len(result) < len(self.regions):
            remaining = sorted(
                [i for i in range(len(self.regions)) if i not in result],
                key=lambda idx: (self.regions[idx].center_y, self.regions[idx].center_x)
            )
            result.extend(remaining)
        
        return result


class LayoutSorter:
    """Main class for sorting layout regions into reading order."""
    
    def __init__(self, column_threshold: float = 50):
        self.column_detector = ColumnDetector(margin_threshold=column_threshold)
    
    def load_layout_json(self, json_path: str) -> List[Region]:
        """Load regions from JSON file."""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        regions = []
        for idx, region_data in enumerate(data['regions']):
            region = Region.from_dict(region_data, idx)
            regions.append(region)
        
        return regions
    
    def sort_regions(self, regions: List[Region]) -> List[Region]:
        """
        Sort regions into human-readable order.
        
        Args:
            regions: List of Region objects
            
        Returns:
            Sorted list of regions
        """
        if not regions:
            return []
        
        # Strategy: Detect columns first, then sort within columns
        columns = self.column_detector.detect_columns(regions)
        
        if len(columns) <= 1:
            # Single column or no columns - use graph-based sorting
            return self._sort_single_column(regions)
        else:
            # Multiple columns - sort each column then merge
            return self._sort_multi_column(columns)
    
    def _sort_single_column(self, regions: List[Region]) -> List[Region]:
        """Sort regions in a single column using graph."""
        graph = ReadingOrderGraph(regions)
        graph.build_heuristic_edges()
        sorted_indices = graph.topological_sort()
        
        return [regions[idx] for idx in sorted_indices]
    
    def _sort_multi_column(self, columns: List[List[Region]]) -> List[Region]:
        """Sort regions in multi-column layout."""
        # Sort columns by their leftmost position
        columns = sorted(columns, key=lambda col: min(r.x1 for r in col))
        
        # For each column, sort internally
        sorted_columns = []
        for col in columns:
            if len(col) > 1:
                sorted_col = self._sort_single_column(col)
            else:
                sorted_col = col
            sorted_columns.append(sorted_col)
        
        # Merge columns: read top-to-bottom in each column, left-to-right across columns
        # Use row-based merging
        result = []
        col_pointers = [0] * len(sorted_columns)
        
        while any(ptr < len(col) for ptr, col in zip(col_pointers, sorted_columns)):
            # Find next region with minimum y position
            candidates = []
            for col_idx, (ptr, col) in enumerate(zip(col_pointers, sorted_columns)):
                if ptr < len(col):
                    candidates.append((col[ptr].center_y, col[ptr].center_x, col_idx))
            
            if not candidates:
                break
            
            # Choose region with smallest y, then smallest x
            candidates.sort()
            _, _, chosen_col_idx = candidates[0]
            
            region = sorted_columns[chosen_col_idx][col_pointers[chosen_col_idx]]
            result.append(region)
            col_pointers[chosen_col_idx] += 1
        
        return result
    
    def sort_json_file(self, input_json: str, output_json: str):
        """
        Sort a layout JSON file and save results.
        
        Args:
            input_json: Path to input JSON (from detect.py)
            output_json: Path to output sorted JSON
        """
        # Load original data
        with open(input_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Load and sort regions
        regions = self.load_layout_json(input_json)
        sorted_regions = self.sort_regions(regions)
        
        # Create output data
        output_data = {
            'image_path': data['image_path'],
            'total_regions': data['total_regions'],
            'labels': data['labels'],
            'average_confidence': data['average_confidence'],
            'reading_order': []
        }
        
        # Add sorted regions with reading order
        for order, region in enumerate(sorted_regions, 1):
            region_data = {
                'reading_order': order,
                'original_index': region.index,
                'label': region.label,
                'score': region.score,
                'bbox': [region.x1, region.y1, region.x2, region.y2],
                'center': [region.center_x, region.center_y],
                'area': region.area,
                'width': region.width,
                'height': region.height
            }
            output_data['reading_order'].append(region_data)
        
        # Save output
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"Sorted {len(sorted_regions)} regions")
        print(f"Output saved to: {output_json}")


def batch_sort_folder(input_folder: str, output_folder: str):
    """
    Batch process all layout JSON files in a folder.
    
    Args:
        input_folder: Folder containing layout.json files (from detect.py)
        output_folder: Folder to save sorted results
    """
    print("=" * 80)
    print("LAYOUT SORTING - BATCH PROCESSING")
    print("=" * 80 + "\n")
    
    os.makedirs(output_folder, exist_ok=True)
    
    sorter = LayoutSorter()
    
    # Find all layout.json files
    processed = 0
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file == 'layout.json':
                input_path = os.path.join(root, file)
                
                # Create corresponding output path
                rel_path = os.path.relpath(root, input_folder)
                output_dir = os.path.join(output_folder, rel_path)
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, 'sorted_layout.json')
                
                print(f"Processing: {input_path}")
                
                try:
                    sorter.sort_json_file(input_path, output_path)
                    processed += 1
                    print()
                except Exception as e:
                    print(f"ERROR: {str(e)}\n")
    
    print("=" * 80)
    print(f"Batch processing complete: {processed} files processed")
    print("=" * 80)


def main():
    """Main function for command-line usage."""
    print("\n" + "=" * 80)
    print("LAYOUT SORTING MODULE")
    print("=" * 80 + "\n")
    
    if len(sys.argv) < 2:
        # Default mode: process ../output folder from detect.py
        input_folder = "../output"
        output_folder = "../sorted_output"
        print(f"Using default paths:")
        print(f"  Input: {input_folder}")
        print(f"  Output: {output_folder}\n")
    elif len(sys.argv) == 2:
        input_folder = sys.argv[1]
        output_folder = "../sorted_output"
    else:
        input_folder = sys.argv[1]
        output_folder = sys.argv[2]
    
    if not os.path.exists(input_folder):
        print(f"ERROR: Input folder not found: {input_folder}")
        print("\nUsage:")
        print("  python sort.py [input_folder] [output_folder]")
        print("\nExample:")
        print("  python sort.py ../output ../sorted_output")
        return
    
    batch_sort_folder(input_folder, output_folder)


if __name__ == "__main__":
    main()
