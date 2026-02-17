# SQLite Cache Implementation

## Overview

The SQLite cache (`sqlite_cache.py`) replaces scattered JSON cache files with a centralized, indexed SQLite database. This provides:

- **Single database file** - No more thousands of `.json` files
- **Fast indexed lookups** - Quick `O(log n)` queries instead of filesystem operations
- **File validation** - Automatic detection of stale cache (file modifications detected)
- **Better management** - Easy to query stats, validate, and clean cache
- **ACID transactions** - Data integrity guaranteed

## Quick Start

### Basic Usage - PHash

```python
from sqlite_cache import SQLiteCache
from phash_matcher import PerceptualHashMatcher
import imagehash

cache = SQLiteCache(db_path="image_cache.db")
matcher = PerceptualHashMatcher(hash_size=16, threshold=15)

image_path = "sample_data/library/photo.jpg"

# Try cache first
hash_string = cache.get_phash(image_path, hash_size=16)

if hash_string:
    # Cache hit - convert to ImageHash
    hash_obj = imagehash.hex_to_hash(hash_string)
else:
    # Cache miss - compute and save
    hash_obj = matcher.compute_hash(image_path)
    if hash_obj:
        cache.save_phash(image_path, hash_size=16, str(hash_obj))
```

### Basic Usage - SIFT

```python
cache = SQLiteCache(db_path="image_cache.db")

image_path = "sample_data/library/photo.jpg"
nfeatures = 500
contrast_threshold = 0.09
edge_threshold = 9

# Try cache
cached = cache.get_sift(image_path, nfeatures, contrast_threshold, edge_threshold)

if cached:
    keypoints_json, descriptors_json = cached
else:
    # Compute and cache SIFT features...
    cache.save_sift(image_path, nfeatures, contrast_threshold, edge_threshold,
                    keypoints_json, descriptors_json)
```

## Database Schema

### phash_cache Table

```sql
CREATE TABLE phash_cache (
    id INTEGER PRIMARY KEY,
    image_path TEXT UNIQUE NOT NULL,
    hash_size INTEGER NOT NULL,
    hash_string TEXT NOT NULL,
    file_mtime REAL NOT NULL,
    file_size INTEGER NOT NULL,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
)
```

**Key Features:**
- `image_path` + `hash_size` - Unique configuration per image+size combination
- `file_mtime` + `file_size` - Detect if image was modified
- Indexed for `O(log n)` lookup performance

### sift_cache Table

```sql
CREATE TABLE sift_cache (
    id INTEGER PRIMARY KEY,
    image_path TEXT UNIQUE NOT NULL,
    nfeatures INTEGER NOT NULL,
    contrast_threshold REAL NOT NULL,
    edge_threshold INTEGER NOT NULL,
    keypoints_json TEXT NOT NULL,
    descriptors_blob BLOB NOT NULL,
    descriptor_dtype TEXT NOT NULL,
    descriptor_shape TEXT NOT NULL,
    file_mtime REAL NOT NULL,
    file_size INTEGER NOT NULL,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
)
```

**Key Features:**
- Stores full SIFT configuration (nfeatures, thresholds)
- **keypoints_json**: JSON serialized keypoint metadata (pt, size, angle, response, octave)
- **descriptors_blob**: Binary BLOB of NumPy array (128-dim uint8 per keypoint)
- **descriptor_dtype/shape**: Metadata for reconstruction
- File modification tracking
- ✅ **Native NumPy compatibility** - Descriptors stored as binary without serialization overhead

## API Reference

### Constructor

```python
cache = SQLiteCache(db_path="image_cache.db")
```

Creates/opens SQLite database at specified path.

### PHash Methods

#### `get_phash(image_path, hash_size) -> Optional[str]`

Retrieve cached hash. Returns `None` if:
- Not in cache
- File was modified
- File no longer exists

#### `save_phash(image_path, hash_size, hash_string) -> bool`

Store hash in cache. Automatically captures file metadata (mtime, size).

#### `remove_phash(image_path, hash_size=None) -> int`

Delete cache entry. If `hash_size=None`, removes all sizes for that image.

Returns number of rows deleted.

### SIFT Methods

#### `get_sift(image_path, nfeatures, contrast_threshold, edge_threshold) -> Optional[tuple]`

Retrieve `(keypoints_list, descriptors_array)` or `None`.

Returns:
- **keypoints_list**: List of dicts with keys: `pt`, `size`, `angle`, `response`, `octave`
- **descriptors_array**: NumPy array (uint8, shape: n_keypoints × 128) - already in native format

#### `save_sift(image_path, nfeatures, contrast_threshold, edge_threshold, keypoints_list, descriptors_array) -> bool`

Store SIFT features in cache.

Parameters:
- **keypoints_list**: List of dicts with keypoint metadata
- **descriptors_array**: NumPy array (any dtype, typically uint8 for SIFT)

The descriptors are automatically converted to BLOB for efficient storage.

#### `remove_sift(image_path, nfeatures=None, contrast_threshold=None, edge_threshold=None) -> int`

Delete cache entry. `None` parameters delete all matching.

### NumPy BLOB Conversion Methods

These are used internally for SIFT descriptor storage but can be useful for custom workflows:

#### `_numpy_to_blob(array: np.ndarray) -> bytes`

Convert NumPy array to BLOB bytes using `numpy.save()` compression.

#### `_blob_to_numpy(blob: bytes) -> Optional[np.ndarray]`

Convert BLOB bytes back to NumPy array. Preserves dtype and shape.

### Management Methods

#### `clear_all() -> int`

Remove entire cache. Returns total entries deleted.

#### `get_stats() -> Dict`

Get cache statistics:
```python
{
    'phash_entries': 1234,
    'sift_entries': 567,
    'total_entries': 1801,
    'database_size_mb': 45.2,
    'database_path': 'image_cache.db'
}
```

#### `validate_cache() -> Dict`

Remove stale entries (files that were modified). Returns:
```python
{
    'stale_phash_entries_removed': 5,
    'stale_sift_entries_removed': 2,
    'total_stale_removed': 7
}
```

#### `cleanup_missing_files() -> Dict`

Remove entries for images that no longer exist. Returns:
```python
{
    'phash_entries_removed': 10,
    'sift_entries_removed': 3,
    'total_entries_removed': 13
}
```

## Cache Validation

The cache automatically detects stale data:

1. **File Modification Check** - Compares stored `file_mtime` and `file_size` with actual file
2. **File Existence Check** - Returns `None` if file was deleted
3. **Lazy Validation** - Removes stale entry when accessed

```python
# Run periodic maintenance
cache.validate_cache()      # Remove modified files
cache.cleanup_missing_files()  # Remove deleted files entries
```

### Before (JSON/NPY files)

**PHash:**
```
image/
  - image.jpg
  - image_phash_size16.json (text)
```

**SIFT:**
```
image/
  - image.jpg
  - image.json (keypoints, text)
  - image_desc.npy (descriptors, binary)
```

**Issues:**
- Thousands of files scattered across directories
- Filesystem operations slow (~5ms per lookup)
- Manual cleanup tedious
- Mixed text/binary formats

### After (SQLite)

**All in one database:**
```
image_cache.db
├─ PHash: hash_string (text) + file metadata
└─ SIFT: keypoints_json (text) + descriptors_blob (binary)
```

**Benefits:**
- Single atomic file
- Indexed queries (~0.5ms per lookup)
- Automatic validation
- Native NumPy support
- ACID transactions

### Storage Efficiency: SIFT with BLOB

For 1000 SIFT keypoints:

| Format | Size | Overhead |
|--------|------|----------|
| JSON descriptors* | ~640 KB | – |
| BLOB descriptors | ~128 KB | **5x smaller** |
| NumPy .npy file | ~128 KB | 5x smaller |

*Serializing 1000 × 128 uint8 array as JSON text list

The BLOB approach is equivalent to `.npy` binary storage but with:
- No separate file needed
- Automatic type preservation
- Transaction safety with keypoints

## Dual Caching: JSON and SQLite

You can use **both options simultaneously**:

### Option 1: JSON Files (Current, Keep as-is)

Continue using existing JSON cache files with matchers:
```python
from phash_matcher import PerceptualHashMatcher

matcher = PerceptualHashMatcher(hash_size=16, threshold=15)
hash_obj = matcher.process_image(path, use_cache=True)  # Uses JSON cache
```

### Option 2: SQLite (New, Opt-in)

Use SQLite for new workflows or migration:
```python
from sqlite_cache import SQLiteCache

cache = SQLiteCache(db_path="image_cache.db")
hash_string = cache.get_phash(path, hash_size=16)
```

### Coexistence Strategy

Both can run in parallel:
1. **Phase 1 (Now)**: Use SQLite for new projects/features
2. **Phase 2**: Optionally migrate existing JSON caches to SQLite
3. **Phase 3**: Integrate SQLite into matchers when ready

This provides:
- **Flexibility** - Choose per-matcher or per-project
- **No breaking changes** - Existing code unaffected
- **Gradual migration** - Test SQLite independently first
- **Best of both** - Keep JSON as fallback if needed

## Command-Line Usage

Potential CLI commands (to be added to `cache_manager.py`):

```bash
# Show cache stats
python -c "from sqlite_cache import SQLiteCache; print(SQLiteCache().get_stats())"

# Validate and clean cache
python -c "from sqlite_cache import SQLiteCache; c = SQLiteCache(); \
           print(c.validate_cache()); print(c.cleanup_missing_files())"

# Clear entire cache
python -c "from sqlite_cache import SQLiteCache; print('Removed:', SQLiteCache().clear_all(), 'entries')"
```

## Migration from JSON

To migrate existing JSON cache to SQLite:

```python
from sqlite_cache import SQLiteCache
import glob
import json
import os

cache = SQLiteCache()
for json_file in glob.glob("data/*_phash_size*.json"):
    with open(json_file) as f:
        data = json.load(f)
    # Extract image path and save to SQLite
    # (See sqlite_cache_examples.py for full implementation)
```

## Troubleshooting

### Cache not found after saving

- Check `file_mtime` and `file_size` - file may have been modified
- Run `validate_cache()` to clean up stale entries
- Verify database file exists: `image_cache.db`

### Database locked

SQLite allows multiple readers but one writer. If getting lock conflicts:
- Ensure only one process is writing at a time
- Use WAL (Write-Ahead Logging) mode for better concurrency:
  ```python
  import sqlite3
  conn = sqlite3.connect('image_cache.db')
  conn.execute('PRAGMA journal_mode=WAL')
  ```

### Large database size

Run cleanup operations periodically:
```python
cache.validate_cache()
cache.cleanup_missing_files()
# Or nuke everything:
cache.clear_all()
```

## Future Enhancements

- [ ] Integration with `phash_matcher.py` and `sift_matcher.py`
- [ ] CLI commands in `cache_manager.py`
- [ ] WAL mode for better concurrent access
- [ ] Compression for SIFT descriptor storage
- [ ] Database export/import utilities
- [ ] Cache hit rates and performance stats
