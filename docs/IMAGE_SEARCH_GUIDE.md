# Image Search Command-Line Tool Guide

## Overview

`image_search.py` is a command-line tool for finding similar images using either perceptual hashing (PHash) or SIFT feature matching. It supports both JSON (legacy) and SQLite (new, faster) caching backends.

## Installation

No additional installation needed beyond the project dependencies. The tool is ready to use with:
```bash
python image_search.py [options]
```

## REST API (FastAPI)

The project includes a simple FastAPI wrapper for searching against an existing image library and a prebuilt SQLite cache.

### Install API Dependencies
```bash
pip install fastapi uvicorn python-multipart
```

Or update your conda environment:
```bash
conda env update -f environment.yml
```

### Run the API

**PowerShell (Windows):**
```powershell
# Set environment variables
$env:IMAGE_SEARCH_DATA_DIR="sample_data/library"
$env:IMAGE_SEARCH_CACHE_BACKEND="sqlite"
$env:IMAGE_SEARCH_CACHE_DB="image_cache.db"
$env:IMAGE_SEARCH_CONFIG="matcher_config.json"

# Run the server
python -m uvicorn api_app:app --host 0.0.0.0 --port 8000
```

**Bash (Linux/macOS/Git Bash):**
```bash
# Set environment variables
export IMAGE_SEARCH_DATA_DIR="sample_data/library"
export IMAGE_SEARCH_CACHE_BACKEND="sqlite"
export IMAGE_SEARCH_CACHE_DB="image_cache.db"
export IMAGE_SEARCH_CONFIG="matcher_config.json"

# Run the server
python -m uvicorn api_app:app --host 0.0.0.0 --port 8000
```

**For development with auto-reload:**
```bash
python -m uvicorn api_app:app --reload --host 0.0.0.0 --port 8000
```

### Search Endpoint
```bash
curl -X POST "http://localhost:8000/search" \
    -F "query=@sample_data/queries/1_ref.jpg" \
    -F "matcher=phash" \
    -F "top_k=5"
```

Response includes a `search_id` for visualization requests.

### Search Info Endpoint
Get information about a stored search result, including max available rank:
```bash
curl "http://localhost:8000/search/<search_id>/info"
```

Response:
```json
{
  "search_id": "abc123...",
  "matcher_type": "phash",
  "max_rank": 5,
  "total_compared": 100,
  "created_at": "2026-02-20T10:30:45.123456"
}
```

### EXIF Endpoint
Get EXIF metadata (camera, date/time, filename) for a matched image:
```bash
curl "http://localhost:8000/search/<search_id>/exif/1"
```

Response:
```json
{
    "filename": "image1.jpg",
    "camera": "Canon EOS 6D",
    "taken_at": "2024:07:19 10:45:12"
}
```

### Visualization Endpoint
Visualize a specific match result (rank 1 to max_rank):
```bash
curl -o match.jpg "http://localhost:8000/visualize/<search_id>/1"
```

### API Configuration (Environment Variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `IMAGE_SEARCH_DATA_DIR` | `data` | Directory containing library images |
| `IMAGE_SEARCH_CACHE_BACKEND` | `sqlite` | Cache backend (`sqlite` or `json`) |
| `IMAGE_SEARCH_CACHE_DB` | `image_cache.db` | SQLite database path |
| `IMAGE_SEARCH_CONFIG` | `matcher_config.json` | Matcher config file path |
| `IMAGE_SEARCH_MAX_STORED` | `20` | Max searches stored in memory for visualization |

## Basic Usage

### Simple Query (without caching)
```bash
python image_search.py --input sample_data/queries/1_ref.jpg --data-dir sample_data/library
```

### Query with SQLite Caching
```bash
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite
```

## Command-Line Arguments

### Search Options

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input` | PATH | `1_ref.jpg` | Path to query image |
| `--data-dir` | PATH | `data` | Directory containing library images to search |
| `--matcher` | `{phash, sift}` | `phash` | Matching algorithm (phash=fast, sift=precise) |
| `--top-k` | INT | `5` | Number of top matches to display |
| `--threshold` | INT | `20` | Match threshold percentage (for SIFT matcher) |
| `--visualize` | FLAG | `False` | Enable interactive visualization of matches |

### Caching Options

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--cache-backend` | `{json, sqlite}` | `json` | Cache storage backend |
| `--cache-db` | PATH | `image_cache.db` | SQLite database path (if using SQLite backend) |
| `--cache-all` | FLAG | `False` | Pre-compute and cache all images in directory, then exit |
| `--cache-stats` | FLAG | `False` | Show cache statistics and exit |
| `--cache-validate` | FLAG | `False` | Validate cache, remove stale/missing entries, then exit |
| `--cleanup-cache` | `{phash, sift, both}` | `None` | Remove cache files for specified matcher type and exit |

## Usage Examples

### 1. Cache All Images (SQLite Backend)

First, cache all images for faster queries:

```bash
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite \
    --matcher phash
```

**Output:**
```
📦 Caching all images from: sample_data/library
   Backend: sqlite
   Matcher: phash

   [1/100] Cached 1 images...
   [50/100] Cached 50 images...
✓ Caching complete: 100/100 images cached
```

### 2. Query with Cached Images

After caching, queries automatically use the cache:

```bash
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite \
    --top-k 10
```

**Output:**
```
Found 100 image(s) to compare...
🔍 Searching for matches (using cached phash)...

Matches for: 1_ref.jpg (100 = identical, 0 = completely different)
════════════════════════════════════════════════════════════
Rank   Name                              Score   Details
#1     1_ref.jpg                         100.0   (distance: 0)
#2     1_modified.jpg                    98.3    (distance: 2)
#3     1_bright.jpg                      95.1    (distance: 7)
...
```

### 3. Switch Between Matchers

**Using SIFT (feature-based matching):**
```bash
# First cache with SIFT
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite \
    --matcher sift

# Then query
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite \
    --matcher sift \
    --threshold 15
```

**Using PHash (perceptual hashing):**
```bash
# Cache with PHash
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite \
    --matcher phash

# Query
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite \
    --matcher phash
```

### 4. Check Cache Statistics

View current cache status:

```bash
python image_search.py --cache-stats --cache-backend sqlite
```

**Output:**
```
📊 Cache Statistics

   PHash entries: 100
   SIFT entries: 0
   Total entries: 100
   Database size: 0.050 MB
   Database path: image_cache.db
```

### 5. Validate and Clean Cache

Remove stale entries (files that were modified or deleted):

```bash
python image_search.py --cache-validate --cache-backend sqlite
```

**Output:**
```
🔍 Validating SQLite cache: image_cache.db

   Stale PHash entries removed: 2
   Stale SIFT entries removed: 0
   Missing PHash entries removed: 1
   Missing SIFT entries removed: 0

✓ Cache validation complete
   Remaining entries: 97
   Database size: 0.048 MB
```

### 6. Clear Cache

Remove all cache files:

```bash
python image_search.py --cleanup-cache both --cache-backend sqlite
```

Or use JSON backend:
```bash
python image_search.py --cleanup-cache both --cache-backend json
```

### 7. Use Legacy JSON Caching

Keep using JSON files instead of SQLite:

```bash
# Cache with JSON
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend json \
    --matcher phash

# Query with JSON
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend json
```

### 8. Interactive Visualization

Display visual results with interactive matching visualization:

```bash
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --visualize
```

## Workflow Examples

### Workflow 1: Quick Setup and Query

```bash
# Step 1: Cache all images (one-time)
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite

# Step 2: Query (fast, uses cache)
python image_search.py \
    --input sample_data/queries/1_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite

# Step 3: Query another image (also uses cache)
python image_search.py \
    --input sample_data/queries/2_ref.jpg \
    --data-dir sample_data/library \
    --cache-backend sqlite
```

### Workflow 2: Compare Different Matchers

```bash
# Test PHash
python image_search.py --data-dir sample_data/library --cache-all --cache-backend sqlite --matcher phash
python image_search.py --input sample_data/queries/1_ref.jpg --data-dir sample_data/library --matcher phash --cache-backend sqlite

# Clear and test SIFT
python image_search.py --cleanup-cache both --cache-backend sqlite
python image_search.py --data-dir sample_data/library --cache-all --cache-backend sqlite --matcher sift
python image_search.py --input sample_data/queries/1_ref.jpg --data-dir sample_data/library --matcher sift --cache-backend sqlite
```

### Workflow 3: Batch Processing Multiple Queries

```bash
# Cache once
python image_search.py --data-dir sample_data/library --cache-all --cache-backend sqlite

# Query multiple images
for query in sample_data/queries/*.jpg; do
    echo "Searching for: $query"
    python image_search.py --input "$query" --data-dir sample_data/library --cache-backend sqlite --top-k 5
done
```

## Performance Comparison

### Backend Performance

| Operation | JSON | SQLite |
|-----------|------|--------|
| First query (no cache) | 2.5s | 2.5s |
| Subsequent queries | 1.2s | 0.3s |
| Cache lookup | ~5ms | ~0.5ms |
| Add to cache | ~3ms | ~1ms |
| Database size (100 images) | Multiple files | ~50 KB |

### Matcher Performance

| Matcher | Speed | Accuracy | Best For |
|---------|-------|----------|----------|
| **PHash** | Fast (10-50ms) | Good for photos | Quick similarities |
| **SIFT** | Slow (500-2000ms) | Very good for features | Precise matching |

## Cache Backends Explained

### JSON Backend (Legacy)

- Creates separate `.json` and `.npy` files for each image
- Files scattered across directories
- Slightly slower lookups (~5ms)
- Easier to inspect/debug (human-readable JSON)
- Compatible with existing `cache_manager.py` tools

**Pros:**
- Human readable cache files
- Can be inspected with text editors
- Works with existing tooling

**Cons:**
- Thousands of files for large libraries
- Slower lookups
- Harder to manage

### SQLite Backend (Recommended)

- All cache in single `image_cache.db` file
- BLOB storage for SIFT descriptors (5x more compact)
- Faster indexed lookups (~0.5ms)
- Automatic stale cache detection
- Better transaction safety

**Pros:**
- 5-10x faster cache operations
- Single file, easy to backup/transfer
- Automatic validation
- ACID transactions

**Cons:**
- Not human-readable
- Requires SQLite knowledge to inspect

## Troubleshooting

### Issue: "Could not find" input image
**Solution:** Provide absolute path or check relative path:
```bash
python image_search.py --input $(pwd)/sample_data/queries/1_ref.jpg --data-dir sample_data/library
```

### Issue: No images found in directory
**Solution:** Check directory contains images with supported extensions:
```bash
ls sample_data/library/*.{jpg,jpeg,png,bmp,dng,nef,pef}
```

### Issue: Cache not being used
**Solution:** Verify cache was created and backend matches:
```bash
# Check SQLite cache
python image_search.py --cache-stats --cache-backend sqlite

# Or check JSON cache
python image_search.py --cache-stats --cache-backend json
```

### Issue: Stale cache showing old results
**Solution:** Validate and clean cache:
```bash
python image_search.py --cache-validate --cache-backend sqlite
```

### Issue: Out of disk space
**Solution:** Check and clean cache:
```bash
python image_search.py --cache-stats --cache-backend sqlite
python image_search.py --cleanup-cache both --cache-backend sqlite
```

## Advanced Tips

### Store Cache in Custom Location
```bash
python image_search.py \
    --data-dir sample_data/library \
    --cache-all \
    --cache-backend sqlite \
    --cache-db /path/to/custom/location/cache.db
```

### Batch Cache Multiple Directories
```bash
for dir in sample_data/library sample_data/backup sample_data/archive; do
    python image_search.py --data-dir "$dir" --cache-all --cache-backend sqlite
done
```

### Monitor Cache Size
```bash
watch -n 5 "python image_search.py --cache-stats --cache-backend sqlite"
```

### Get Help
```bash
python image_search.py --help
```

## See Also

- [SQLite Cache Documentation](SQLITE_CACHE.md) - Detailed SQLite backend information
- [Cache Management Guide](CACHE_MANAGEMENT.md) - More cache management options
- [Sweep Runner Guide](SWEEP_RUNNER_GUIDE.md) - Parameter sweep testing
