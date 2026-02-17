"""
Example usage of SQLiteCache with image matchers.

This demonstrates how to integrate SQLite caching with existing matchers
as an optional standalone layer. SQLite provides:
- BLOB storage for SIFT descriptors (native NumPy compatibility)
- JSON for keypoints and PHash
- Automatic file validation
"""

from sqlite_cache import SQLiteCache
from phash_matcher import PerceptualHashMatcher
import imagehash
import numpy as np
import os


# ============================================================================
# EXAMPLE 1: Manual SQLite cache usage with PHash
# ============================================================================

def example_phash_with_sqlite():
    """Show how to use SQLite cache manually with PHash matcher."""
    
    # Initialize cache (creates image_cache.db in current directory)
    cache = SQLiteCache(db_path="image_cache.db")
    
    # Initialize matcher
    matcher = PerceptualHashMatcher(hash_size=16, threshold=15)
    
    image_path = "sample_data/library/image1.jpg"
    
    # Try to get hash from SQLite cache
    hash_string = cache.get_phash(image_path, hash_size=16)
    
    if hash_string:
        # Cache hit! Convert back to ImageHash object
        hash_obj = imagehash.hex_to_hash(hash_string)
        print(f"✓ Loaded from cache: {hash_string}")
    else:
        # Cache miss - compute and store
        hash_obj = matcher.compute_hash(image_path)
        if hash_obj:
            hash_string = str(hash_obj)
            cache.save_phash(image_path, hash_size=16, hash_string=hash_string)
            print(f"✓ Computed and cached: {hash_string}")


# ============================================================================
# EXAMPLE 2: SIFT caching with BLOB descriptors (efficient binary storage)
# ============================================================================

def example_sift_with_sqlite():
    """
    Show how to use SQLite BLOB storage for SIFT descriptors.
    
    This is more efficient than JSON because:
    - Native NumPy compatibility (no serialization overhead)
    - Smaller storage (binary vs JSON text)
    - Atomic transactions (keypoints + descriptors together)
    """
    
    cache = SQLiteCache(db_path="image_cache.db")
    
    image_path = "sample_data/library/photo.jpg"
    nfeatures = 500
    contrast_threshold = 0.09
    edge_threshold = 9
    
    # Try cache first
    cached = cache.get_sift(image_path, nfeatures, contrast_threshold, edge_threshold)
    
    if cached:
        keypoints_list, descriptors_array = cached
        print(f"✓ Loaded from cache: {len(keypoints_list)} keypoints")
    else:
        # Cache miss - would compute here with cv2.SIFT
        # Example format:
        keypoints_list = [
            {"pt": [100.5, 200.3], "size": 3.0, "angle": 45.0, "response": 0.5, "octave": 0},
            {"pt": [150.2, 250.1], "size": 4.0, "angle": 90.0, "response": 0.7, "octave": 1},
        ]
        # Create dummy descriptors (typically: num_keypoints x 128, dtype=uint8)
        descriptors_array = np.random.randint(0, 256, (2, 128), dtype=np.uint8)
        
        # Save to SQLite (BLOB storage)
        cache.save_sift(image_path, nfeatures, contrast_threshold, edge_threshold,
                       keypoints_list, descriptors_array)
        print(f"✓ Computed and cached: {len(keypoints_list)} keypoints, "
              f"descriptors shape={descriptors_array.shape}, dtype={descriptors_array.dtype}")


# ============================================================================
# EXAMPLE 3: Batch caching library images
# ============================================================================

def example_cache_library():
    """Cache all images in library directory using SQLite."""
    
    cache = SQLiteCache(db_path="image_cache.db")
    matcher = PerceptualHashMatcher(hash_size=16, threshold=15)
    
    library_dir = "sample_data/library"
    image_paths = [
        os.path.join(library_dir, f) 
        for f in os.listdir(library_dir) 
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    ]
    
    for image_path in image_paths:
        # Skip if already cached
        if cache.get_phash(image_path, hash_size=16):
            continue
        
        # Compute and cache
        hash_obj = matcher.compute_hash(image_path)
        if hash_obj:
            cache.save_phash(image_path, hash_size=16, hash_string=str(hash_obj))
            print(f"✓ Cached: {os.path.basename(image_path)}")
    
    # Show stats
    stats = cache.get_stats()
    print(f"\nCache stats: {stats['phash_entries']} PHash entries, "
          f"{stats['sift_entries']} SIFT entries, "
          f"{stats['database_size_mb']:.2f} MB")


# ============================================================================
# EXAMPLE 4: Cache validation and maintenance
# ============================================================================

def example_cache_maintenance():
    """Demonstrate cache validation and cleanup."""
    
    cache = SQLiteCache(db_path="image_cache.db")
    
    # Remove stale entries (files that were modified)
    print("Validating cache...")
    validation = cache.validate_cache()
    print(f"  Removed {validation['stale_phash_entries_removed']} stale PHash entries")
    print(f"  Removed {validation['stale_sift_entries_removed']} stale SIFT entries")
    
    # Remove entries for missing files
    print("\nCleaning up missing files...")
    cleanup = cache.cleanup_missing_files()
    print(f"  Removed {cleanup['phash_entries_removed']} PHash entries")
    print(f"  Removed {cleanup['sift_entries_removed']} SIFT entries")
    
    # Show final stats
    stats = cache.get_stats()
    print(f"\nFinal stats:")
    print(f"  PHash entries: {stats['phash_entries']}")
    print(f"  SIFT entries: {stats['sift_entries']}")
    print(f"  Database size: {stats['database_size_mb']:.2f} MB")


# ============================================================================
# EXAMPLE 5: NumPy BLOB conversion (for advanced use)
# ============================================================================

def example_numpy_blob_conversion():
    """
    Demonstrate NumPy ↔ BLOB conversion.
    
    This is used internally but can be useful for custom workflows.
    """
    
    cache = SQLiteCache()
    
    # Create a sample NumPy array (e.g., SIFT descriptors)
    original = np.random.randint(0, 256, (100, 128), dtype=np.uint8)
    
    # Convert to BLOB
    blob = cache._numpy_to_blob(original)
    print(f"Original array: shape={original.shape}, dtype={original.dtype}, size={original.nbytes} bytes")
    print(f"BLOB size: {len(blob)} bytes (after numpy.save compression)")
    
    # Convert back from BLOB
    recovered = cache._blob_to_numpy(blob)
    
    # Verify
    assert np.array_equal(original, recovered), "Data mismatch!"
    print(f"✓ Round-trip successful: arrays are identical")


# ============================================================================
# EXAMPLE 6: Comparison - JSON vs SQLite storage
# ============================================================================

def example_storage_comparison():
    """Show storage efficiency differences."""
    
    print("Storage Efficiency Comparison")
    print("=" * 60)
    
    # SIFT descriptors: 1000 keypoints
    num_keypoints = 1000
    
    # Keypoints (same in both)
    keypoints = [
        {"pt": [float(i), float(i*2)], "size": 3.0, "angle": 45.0, "response": 0.5, "octave": 0}
        for i in range(num_keypoints)
    ]
    kp_json = str(keypoints).encode()
    print(f"Keypoints JSON size: {len(kp_json) / 1024:.1f} KB")
    
    # Descriptors: 1000 x 128 uint8 array
    descriptors = np.random.randint(0, 256, (num_keypoints, 128), dtype=np.uint8)
    
    # JSON storage (if you serialize as text)
    desc_json = str(descriptors.tolist()).encode()
    print(f"Descriptors as JSON: {len(desc_json) / 1024:.1f} KB")
    
    # BLOB storage
    cache = SQLiteCache()
    desc_blob = cache._numpy_to_blob(descriptors)
    print(f"Descriptors as BLOB: {len(desc_blob) / 1024:.1f} KB")
    
    compression = len(desc_json) / len(desc_blob)
    print(f"\nBLOB is {compression:.1f}x more compact than JSON")


if __name__ == "__main__":
    print("SQLiteCache Examples\n")
    print("=" * 60)
    
    # Uncomment to run examples:
    # example_phash_with_sqlite()
    # example_sift_with_sqlite()
    # example_cache_library()
    # example_cache_maintenance()
    # example_numpy_blob_conversion()
    # example_storage_comparison()
