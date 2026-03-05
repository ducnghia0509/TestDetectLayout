# Layout Sorting Module

Module sắp xếp các layout regions đã detect thành reading order (human-readable).

## Thuật toán

### 1. Heuristic-based Analysis
- **Column Detection**: Phát hiện layout multi-column dựa trên khoảng cách ngang
- **Spatial Relationships**: Phân tích vị trí tương đối giữa các regions
  - Above/below relationships
  - Left/right relationships  
  - Horizontal/vertical overlap
  - Distance calculations

### 2. Graph-based Sorting
- **Directed Graph**: Mỗi region là một node
- **Edges**: Thể hiện reading order (A → B = "đọc A trước B")
- **Edge Construction**:
  - Region ở trên → region ở dưới (nếu overlap ngang)
  - Region bên trái → region bên phải (nếu cùng hàng)
  - Cùng column → thứ tự từ trên xuống
- **Topological Sort**: Kahn's algorithm để tìm reading order

### 3. Multi-column Strategy
- Detect số columns
- Sort từng column riêng
- Merge columns theo row-based approach

## Input Format

Input là output từ `detect.py` (layout.json):

```json
{
  "image_path": "...",
  "total_regions": 10,
  "labels": {"text": 8, "image": 2},
  "average_confidence": 0.95,
  "regions": [
    {
      "label": "text",
      "score": 0.98,
      "bbox": [x1, y1, x2, y2],
      "center": [cx, cy],
      "area": 1234.5,
      "width": 100.0,
      "height": 50.0
    }
  ]
}
```

## Output Format

Output là sorted_layout.json với reading_order:

```json
{
  "image_path": "...",
  "total_regions": 10,
  "labels": {"text": 8, "image": 2},
  "average_confidence": 0.95,
  "reading_order": [
    {
      "reading_order": 1,
      "original_index": 5,
      "label": "text",
      "score": 0.98,
      "bbox": [x1, y1, x2, y2],
      ...
    },
    {
      "reading_order": 2,
      "original_index": 0,
      ...
    }
  ]
}
```

## Usage

### 1. Command Line

**Batch process folder:**
```bash
# Mặc định: ../output → ../sorted_output
python sort.py

# Custom paths
python sort.py ../output ../sorted_output
```

**Single file:**
```python
from sort import LayoutSorter

sorter = LayoutSorter()
sorter.sort_json_file('input/layout.json', 'output/sorted_layout.json')
```

### 2. Python API

```python
from sort import LayoutSorter, Region

# Load và sort
sorter = LayoutSorter(column_threshold=50)
regions = sorter.load_layout_json('layout.json')
sorted_regions = sorter.sort_regions(regions)

# Access sorted results
for i, region in enumerate(sorted_regions, 1):
    print(f"{i}. {region.label} at ({region.x1}, {region.y1})")
```

## Folder Structure

```
layout_detect_sort/
├── layout_detect/
│   ├── detect.py           # Layout detection
│   ├── test_layout.py      # Batch detection
│   └── output/             # Detection output
│       ├── image1/
│       │   ├── annotated.jpg
│       │   └── layout.json
│       └── image2/
│           └── ...
└── layout_sort/
    ├── sort.py             # Layout sorting (this module)
    ├── README.md
    └── sorted_output/      # Sorted output
        ├── image1/
        │   └── sorted_layout.json
        └── image2/
            └── ...
```

## Workflow

```
1. Detection Phase (detect.py):
   Image → Layout Detection → layout.json

2. Sorting Phase (sort.py):
   layout.json → Heuristic Analysis → Graph Construction → 
   Topological Sort → sorted_layout.json

3. Usage:
   sorted_layout.json → Extract text in order → Human-readable document
```

## Parameters

### LayoutSorter

- `column_threshold` (float): Khoảng cách tối thiểu giữa các columns (default: 50)

### Heuristic Margins

- `above_margin` (float): Margin để xác định "above" relationship (default: 20)
- `overlap_threshold` (float): Ngưỡng overlap để coi là cùng column (default: 0.3)

## Algorithm Details

### Column Detection

```python
def detect_columns(regions):
    # Sort regions by x position
    # Group regions with gap < threshold into same column
    # Sort each column by y position
```

### Graph Edge Construction

```python
# Rule 1: Clear above relationship
if r1.is_above(r2) and r1.overlaps_horizontally(r2):
    add_edge(r1 → r2)

# Rule 2: Same row, left-to-right
if same_row(r1, r2) and r1.is_left_of(r2):
    add_edge(r1 → r2)

# Rule 3: Same column, top-to-bottom
if same_column(r1, r2) and r1.center_y < r2.center_y:
    add_edge(r1 → r2)
```

### Topological Sort (Kahn's Algorithm)

```python
1. Initialize: queue ← {nodes with in_degree = 0}
2. While queue not empty:
   - Pop node with smallest (y, x) position
   - Add to result
   - Decrement in_degree of neighbors
   - Add neighbors with in_degree = 0 to queue
3. Handle remaining nodes (cycles/disconnected)
```

## Examples

### Example 1: Single Column

```
Input regions (by position):
┌─────┐
│  1  │ Title
├─────┤
│  2  │ Paragraph 1
├─────┤
│  3  │ Image
├─────┤
│  4  │ Paragraph 2
└─────┘

Output: [1, 2, 3, 4]
```

### Example 2: Two Columns

```
Input regions (by position):
┌─────┐  ┌─────┐
│  1  │  │  3  │
├─────┤  ├─────┤
│  2  │  │  4  │
└─────┘  └─────┘

Output: [1, 2, 3, 4]  (column-wise)
or     [1, 3, 2, 4]  (row-wise, depending on y-positions)
```

## Testing

Run with sample data:

```bash
# Step 1: Detect layouts
cd layout_detect
python test_layout.py ../image

# Step 2: Sort layouts
cd ../layout_sort
python sort.py ../layout_detect/output

# Output in: sorted_output/
```

## Integration

Để sử dụng trong pipeline:

```python
# Complete pipeline
from layout_detect.detect import LayoutDetector
from layout_sort.sort import LayoutSorter

# 1. Detect
detector = LayoutDetector()
regions = detector.detect_layout('image.jpg')

# 2. Sort
sorter = LayoutSorter()
sorted_regions = sorter.sort_regions(regions)

# 3. Extract in order
for region in sorted_regions:
    print(f"Read: {region.label} at position {region.index}")
```

## Notes

- Thuật toán tối ưu cho documents với layout đơn giản đến trung bình
- Multi-column phức tạp có thể cần fine-tuning `column_threshold`
- Tables and images được xử lý như regions độc lập
- Có thể extend thêm heuristics cho layouts phức tạp (zig-zag, circular, etc.)
