# Cache Management Guide

## Overview

The project provides multiple tools for cache management:

1. **`image_search.py`** - Simple command-line tool for basic image queries and caching (recommended for most users)
2. **`sweep_runner.py`** - Advanced parameter sweep testing with cache optimization

Choose `image_search.py` for quick queries and `sweep_runner.py` for systematic parameter testing.

## Using image_search.py (Recommended for Basic Use)

The `image_search.py` tool provides simple cache management:

### 1. Cache All Images (SQLite Backend)

```bash
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite \
    --matcher phash
```

### 2. Query with Cached Results

```bash
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite
```

### 3. View Cache Statistics

```bash
python image_search.py --cache-stats --cache-backend sqlite
```

### 4. Validate and Clean Cache

```bash
python image_search.py --cache-validate --cache-backend sqlite
```

### 5. Clear Cache

```bash
python image_search.py --cleanup-cache both --cache-backend sqlite
```

**See [IMAGE_SEARCH_GUIDE.md](IMAGE_SEARCH_GUIDE.md) for complete `image_search.py` documentation.**

---

## Using sweep_runner.py (Advanced Parameter Testing)

### 1. View Cache Statistics
Check current cache status for the library directory:

```bash
python sweep_runner.py --ground-truth ground_truth.json --cache-stats
```

Output example:
```
📊 Cache Statistics for: sample_data/library

   Total images: 381
   PHash cache files: 381
   SIFT keypoint cache files: 0
   SIFT descriptor cache files: 0
   Cache coverage: 100.0%
```

### 2. Generate Cache Before Sweep
Pre-compute features/hashes for all library images with specific parameters:

```bash
# Generate PHash cache
python sweep_runner.py --ground-truth ground_truth.json --generate-cache phash --hash-sizes 8

# Generate SIFT cache
python sweep_runner.py --ground-truth ground_truth.json --generate-cache sift --nfeatures 500 --contrast-thresholds 0.09

# Generate both
python sweep_runner.py --ground-truth ground_truth.json --generate-cache both
```

### 3. Remove Cache After Testing
Clean up cache files to save disk space or prepare for different parameters:

```bash
# Remove PHash cache
python sweep_runner.py --ground-truth ground_truth.json --remove-cache phash

# Remove SIFT cache
python sweep_runner.py --ground-truth ground_truth.json --remove-cache sift

# Remove all cache
python sweep_runner.py --ground-truth ground_truth.json --remove-cache both
```

## Workflow Example

### Scenario: Test multiple PHash parameter combinations

```bash
# Step 1: Generate cache once for all library images
python sweep_runner.py --ground-truth ground_truth.json \
    --generate-cache phash --hash-sizes 8

# Step 2: Run multiple sweeps - they will all reuse the cached hashes
python sweep_runner.py --ground-truth ground_truth.json \
    --matcher phash \
    --hash-sizes 8 --thresholds 5 10 15 \
    --top-k-queries 5  # Quick test with 5 queries

python sweep_runner.py --ground-truth ground_truth.json \
    --matcher phash \
    --hash-sizes 8 --thresholds 20 25 30 \
    --top-k-queries 5

# Step 3: Run full sweep
python sweep_runner.py --ground-truth ground_truth.json \
    --matcher phash --format all

# Step 4: Remove cache when done
python sweep_runner.py --ground-truth ground_truth.json \
    --remove-cache phash
```

### Scenario: Test SIFT with different parameters

```bash
# For SIFT, you need to regenerate cache for each parameter set
# since SIFT parameters (nfeatures, contrast_threshold, etc.) affect feature extraction

# Test nfeatures=500
python sweep_runner.py --ground-truth ground_truth.json \
    --generate-cache sift --nfeatures 500 --contrast-thresholds 0.09 \
    --edge-thresholds 9

python sweep_runner.py --ground-truth ground_truth.json \
    --matcher sift --nfeatures 500 --contrast-thresholds 0.09 \
    --edge-thresholds 9 --match-threshold-percents 15 20 30

python sweep_runner.py --ground-truth ground_truth.json \
    --remove-cache sift

# Test nfeatures=1000
python sweep_runner.py --ground-truth ground_truth.json \
    --generate-cache sift --nfeatures 1000 --contrast-thresholds 0.09 \
    --edge-thresholds 9

python sweep_runner.py --ground-truth ground_truth.json \
    --matcher sift --nfeatures 1000 --contrast-thresholds 0.09 \
    --edge-thresholds 9 --match-threshold-percents 15 20 30

python sweep_runner.py --ground-truth ground_truth.json \
    --remove-cache sift
```

## How Caching Works

### PHash
- **Hash computation is independent of threshold** - only distance comparison depends on threshold
- **Strategy**: Generate cache once with your desired hash_size, reuse across all threshold variations
- **Benefit**: ~100x speedup when testing different thresholds

### SIFT
- **Feature extraction depends on all SIFT parameters** (nfeatures, contrast_threshold, edge_threshold)
- **Strategy**: Regenerate cache only when changing SIFT extraction parameters
- **Benefit**: Avoid recomputing features when only match_threshold_percent changes

## Performance Comparison

With 381 library images:

```
Scenario: 1 query, 10 parameter combinations

Without cache (--no-cache):
  First test:    ~150 seconds
  Total for 10:  ~1500 seconds (25 minutes)

With smart caching:
  Generate cache: ~90 seconds (one-time)
  Each test:      ~1 second
  Total for 10:   ~100 seconds (1.7 minutes)
  
Speedup: ~15x faster!
```

## Tips

1. **Use `--top-k-queries` for quick testing**: Test with 2-5 queries first to verify parameters
2. **Generate cache once**: If you're testing many parameter combinations, generate cache once
3. **Monitor disk space**: Cache files are small (typically <1KB per image) but 381 images = ~381KB
4. **Clear cache between major test runs**: Use `--remove-cache` to ensure fresh results

## Implementation Details

Cache files are stored alongside images:
- PHash: `image_path_phash.json` (hash metadata)
- SIFT: `image_path.json` (keypoints) + `image_path_desc.npy` (descriptors)

All caching operations are logged with progress updates.
