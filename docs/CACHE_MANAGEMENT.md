# Sweep Tool Cache Management Guide

The sweep tool now includes smart cache management to optimize parameter sweeps on large datasets.

## Features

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
