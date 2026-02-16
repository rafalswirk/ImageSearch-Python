# Parameter Sweep Runner - User Guide

## Overview

The **Parameter Sweep Runner** (`sweep_runner.py`) is a command-line tool that tests different parameter combinations for image matching algorithms (PHash and SIFT) against a ground truth dataset to find optimal configurations.

It automatically calculates metrics like **precision**, **recall**, and **F1-score** for each parameter combination, helping you identify the best settings for your use case.

---

## Quick Start

### 1. Prepare Ground Truth File

Create a `ground_truth.json` file with your test cases:

```json
{
  "ground_truth_version": 1,
  "test_cases": [
    {
      "id": "01",
      "name": "Basic test dataset",
      "query_images_dir": "sample_data/queries",
      "search_library": "sample_data/library",
      "matches": [
        {
          "query": "1.jpg",
          "expected_matches": ["000001 (2).jpg", "000001_variant.jpg"]
        },
        {
          "query": "2.jpg",
          "expected_matches": ["000007 (2).jpg"]
        }
      ]
    }
  ]
}
```

**Key fields:**
- `query_images_dir`: Directory containing query images
- `search_library`: Directory containing library images to search within
- `query`: Filename of query image
- `expected_matches`: List of filenames in library that should match this query

### 2. Run Default Sweep

```bash
python sweep_runner.py --ground-truth ground_truth.json
```

This tests both PHash and SIFT with default parameter ranges, evaluating if expected matches rank at position #1 (strictest matching quality test). Generates all report formats.

---

## Usage Examples

### Test Only PHash Matcher

```bash
python sweep_runner.py --ground-truth ground_truth.json --matcher phash
```

### Test Only SIFT Matcher

```bash
python sweep_runner.py --ground-truth ground_truth.json --matcher sift
```

### Custom PHash Parameters

Test specific hash sizes and thresholds:

```bash
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --matcher phash \
  --hash-sizes 12 16 20 \
  --thresholds 8 12 16 20
```

### Custom SIFT Parameters

Fine-tune SIFT detection and matching:

```bash
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --matcher sift \
  --nfeatures 500 1000 2000 \
  --contrast-thresholds 0.02 0.05 0.09 \
  --edge-thresholds 9 15 20 \
  --match-threshold-percents 15 20 30
```

### Specify Output Format

Generate only specific report formats:

```bash
# CSV only (for Excel/Pandas)
python sweep_runner.py --ground-truth ground_truth.json --format csv

# JSON only (for programmatic use)
python sweep_runner.py --ground-truth ground_truth.json --format json

# HTML only (for visualization)
python sweep_runner.py --ground-truth ground_truth.json --format html

# All formats (default)
python sweep_runner.py --ground-truth ground_truth.json --format all
```

### Custom Output Directory

Save reports to a specific directory:

```bash
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --output-dir my_results
```

### Disable Caching

Force fresh feature extraction (slower, no cache reuse):

```bash
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --no-cache
```

### Validate Ground Truth Only

Check if ground truth file is valid without running sweep:

```bash
python sweep_runner.py --ground-truth ground_truth.json --validate-only
```

### Evaluate on Top-K Results

By default, the sweep evaluates if expected matches rank at position #1 (strictest test):

```bash
# Default: checks if expected matches are ranked #1
python sweep_runner.py --ground-truth ground_truth.json
```

To test for other top-k values:

```bash
# Test if expected matches appear in top-5
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --top-k 5

# Test if expected matches appear in top-3
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --top-k 3

# Test against all results (no rank constraint)
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --top-k -1
```

## Complete Command Reference

```bash
python sweep_runner.py [OPTIONS]
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--ground-truth FILE` | Path to ground truth JSON file |

### Matcher Selection

| Argument | Default | Options |
|----------|---------|---------|
| `--matcher` | both | `phash`, `sift`, `both` |

### PHash Parameters

| Argument | Default |
|----------|---------|
| `--hash-sizes` | 8 12 16 20 |
| `--thresholds` | 5 10 15 20 25 |

### SIFT Parameters

| Argument | Default |
|----------|---------|
| `--nfeatures` | 300 500 1000 |
| `--contrast-thresholds` | 0.05 0.09 0.15 |
| `--edge-thresholds` | 9 15 |
| `--match-threshold-percents` | 15 20 30 |

### Output Options

| Argument | Default |
|----------|---------|
| `--output-dir` | sweep_results |
| `--format` | all |
| `--top-k` | 1 (exact rank #1 match) |
| `--no-cache` | (disabled) |
| `--validate-only` | (disabled) |

---

## Understanding Results

### Metrics Explained

**Precision**: Of the images the matcher found, how many were correct matches?
- Formula: TP / (TP + FP)
- Range: 0-1 (higher is better)
- Interpretation: Reduces false positives

**Recall**: Of the expected matches, how many did the matcher find?
- Formula: TP / (TP + FN)
- Range: 0-1 (higher is better)
- Interpretation: Reduces false negatives

**F1 Score**: Harmonic mean of precision and recall
- Formula: 2 * (Precision * Recall) / (Precision + Recall)
- Range: 0-1 (higher is better)
- Interpretation: **Best single metric to optimize**

**Execution Time**: How long did each test take (in seconds)

**Top-K**: By default (`--top-k 1`), only the top-ranked result is considered "found". If you specify a different k value, only top-k results count toward metrics. This reflects real-world usage where you care if the right match ranks highest.

### Output Report Formats

#### CSV Report (`sweep_results.csv`)
- Spreadsheet format
- Import into Excel, Google Sheets, or Pandas
- Columns: matcher_type, parameters, test_case_id, precision, recall, f1_score, time, etc.
- **Best for**: Data analysis, filtering, custom charts

#### JSON Report (`sweep_results.json`)
- Structured format
- Contains all test results with metadata
- **Best for**: Programmatic analysis, integration with other tools

#### HTML Report (`sweep_results.html`)
- Visual summary with tables
- Color-coded F1 scores (green: ≥0.7, yellow: ≥0.4, red: <0.4)
- Quick statistics overview
- **Best for**: Quick review, sharing results

### Console Output Example

```
============================================================
PHash Sweep: 4 hash_sizes × 5 thresholds = 20 combinations
============================================================
✓ [01] 1.jpg                  | Params: hash_size=8, threshold=5 | F1: 0.850
✓ [01] 1.jpg                  | Params: hash_size=8, threshold=10 | F1: 0.920
✓ [01] 1.jpg                  | Params: hash_size=12, threshold=5 | F1: 0.880
...

================================================================================
PARAMETER SWEEP SUMMARY
================================================================================

PHASH
--------------------------------------------------------------------------------
Total tests: 20
Avg F1: 0.8965
Best F1: 0.9500

Best Parameters:
  hash_size: 16
  threshold: 10

Details: Precision=0.9600, Recall=0.9400, Time=0.0234s
```

---

## Workflow: Finding Optimal Parameters

### Step 1: Start with Default Range

```bash
python sweep_runner.py --ground-truth ground_truth.json
```

### Step 2: Identify Winner

Look at console output or HTML report. Note which parameters have highest F1 score.

### Step 3: Refine Around Winner

If best result was `hash_size=16, threshold=10`, refine around it:

```bash
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --matcher phash \
  --hash-sizes 14 15 16 17 18 \
  --thresholds 8 9 10 11 12
```

### Step 4: Validate Results

Check if results are stable across different query images by examining CSV/JSON reports.

### Step 5: Apply Best Parameters

Update your matcher initialization in `image_search.py`:

```python
# From results, if best is hash_size=16, threshold=10
matcher = PerceptualHashMatcher(hash_size=16, threshold=10)
```

---

## Troubleshooting

### Error: "Missing 'ground_truth_version'"

**Issue**: Ground truth file is not valid JSON or missing version field

**Solution**: Ensure your ground_truth.json includes:
```json
{
  "ground_truth_version": 1,
  "test_cases": [...]
}
```

### Error: "Library directory not found"

**Issue**: Path in `search_library` doesn't exist

**Solution**: Use absolute paths or paths relative to script location:
```json
{
  "search_library": "/absolute/path/to/library"
}
```

### Error: "Query not found"

**Issue**: Query image doesn't exist in `query_images_dir`

**Solution**: Verify both directory and filename are correct

### Slow Execution

**Issue**: SIFT sweep with many parameters is slow

**Suggestions**:
- Reduce parameter ranges
- Use `--matcher phash` instead of both
- Disable `--no-cache` to reuse extracted features
- Use smaller parameter test set first

### Results Look Odd

**Issue**: All F1 scores are 0 or very low

**Possible causes**:
- Expected matches don't exist in library directory
- Query images don't exist
- Image formats not recognized

**Solution**: 
1. Run with `--validate-only` to check file references
2. Manually verify image paths
3. Check supported formats (jpg, jpeg, png, bmp, dng, nef, pef)

---

## Advanced Usage

### Running Sweeps Sequentially

```bash
# First: narrow down PHash parameters
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --matcher phash \
  --hash-sizes 12 14 16 18 20 \
  --output-dir results_phash

# Then: find best SIFT parameters
python sweep_runner.py \
  --ground-truth ground_truth.json \
  --matcher sift \
  --nfeatures 500 1000 1500 \
  --output-dir results_sift
```

### Analyzing Results with Python

```python
import json
import pandas as pd

# Load JSON results
with open('sweep_results/sweep_results.json') as f:
    data = json.load(f)

# Convert to DataFrame
df = pd.DataFrame([r for r in data['results']])

# Find best by F1 score
best = df.loc[df['f1_score'].idxmax()]
print(f"Best F1: {best['f1_score']:.4f}")
print(f"Parameters: {best['parameters']}")

# Get top 5 by F1
top_5 = df.nlargest(5, 'f1_score')
print(top_5[['matcher_type', 'query_image', 'f1_score', 'precision', 'recall']])
```

### Batch Testing Multiple Ground Truths

```bash
for gt_file in ground_truth_*.json; do
  python sweep_runner.py \
    --ground-truth "$gt_file" \
    --output-dir "results_$(basename $gt_file .json)"
done
```

---

## Performance Tips

1. **Start with smaller ranges**: Test fewer parameter combinations first
2. **Use caching**: Default behavior reuses extracted features
3. **Test matchers separately**: Use `--matcher phash` or `--matcher sift` 
4. **Small ground truth first**: Start with 5-10 queries, expand later
5. **Focus on F1 score**: Balances precision and recall

---

## File Structure

```
project_root/
├── sweep_runner.py              # CLI tool
├── parameter_sweep.py           # Sweep engine
├── ground_truth_utils.py        # GT helpers
├── sweep_reporter.py            # Report generation
├── ground_truth.json            # Your ground truth
├── sweep_results/               # Generated reports
│   ├── sweep_results.csv
│   ├── sweep_results.json
│   └── sweep_results.html
└── docs/
    └── SWEEP_RUNNER_GUIDE.md    # This file
```

---

## FAQ

**Q: How many query images do I need for reliable results?**
A: Start with 10-20, expand to 50+ for production tuning.

**Q: Should I optimize for precision or recall?**
A: Use F1-score (default). If you must choose, prefer precision to avoid false matches.

**Q: Can I test custom parameters not in defaults?**
A: Yes, pass any values to `--hash-sizes`, `--thresholds`, `--nfeatures`, etc.

**Q: Why is SIFT so slow compared to PHash?**
A: SIFT detects and matches features (more computation). Reduce `--nfeatures` or test fewer values.

**Q: Can I run partial sweeps?**
A: Yes, interrupt with Ctrl+C anytime. Generated reports show results so far.

**Q: What if precision and recall conflict?**
A: F1-score weights them equally. Adjust ground truth or review specific mismatches.

**Q: What does --top-k do?**
A: It evaluates metrics on only the top-k results. Default is `--top-k 1` (expected match ranked at position #1). Use `--top-k 5` to allow matches in top-5, or `--top-k -1` for all results.

**Q: Should I use --top-k?**
A: Yes, it's the default. For exact matching (finding a specific photo or print), `--top-k 1` is the right metric. For broader similarity search, you can use `--top-k -1` to disable the constraint.

**Q: How does top-k affect metrics?**
A: It changes evaluation behavior:
- **`--top-k 1` (default)**: Expected matches must be ranked #1. Strictest test for exact matching.
- **`--top-k 5`**: Expected matches must be in top 5. Suitable for "best matches" UI.
- **`--top-k -1`**: All results count. No rank constraint, overall matcher quality.

---

## Related Files

- [parameter_sweep.py](../parameter_sweep.py) - Core sweep engine
- [ground_truth_utils.py](../ground_truth_utils.py) - Ground truth creation/validation
- [sweep_reporter.py](../sweep_reporter.py) - Report generation
- [image_search.py](../image_search.py) - Main application (apply results here)

