#!/usr/bin/env python
"""Test the SQLiteCache implementation."""

from sqlite_cache import SQLiteCache
import os
import glob
import numpy as np

def test_sqlite_cache():
    """Test basic SQLiteCache functionality."""
    
    # Use a fixed path for testing to avoid Windows temp file locking
    test_db = "test_cache_temp.db"
    
    try:
        # Initialize cache
        cache = SQLiteCache(db_path=test_db)
        print("✓ SQLiteCache initialized")
        
        # Test PHash operations
        test_image = "sample_data/library/1_ref.jpg"
        if os.path.exists(test_image):
            # Save a test hash
            cache.save_phash(test_image, hash_size=16, hash_string="abc123def456")
            print("✓ PHash saved")
            
            # Retrieve it
            retrieved = cache.get_phash(test_image, hash_size=16)
            assert retrieved == "abc123def456", f"Hash mismatch: {retrieved}"
            print("✓ PHash retrieved correctly")
            
            # Check stats
            stats = cache.get_stats()
            assert stats['phash_entries'] == 1, "Stats mismatch"
            print(f"✓ Stats correct: {stats['phash_entries']} phash entries")
            
            # Test removal
            removed = cache.remove_phash(test_image)
            assert removed == 1, "Removal failed"
            print(f"✓ PHash removed: {removed} entry")
            
            # Verify it's gone
            retrieved_again = cache.get_phash(test_image, hash_size=16)
            assert retrieved_again is None, "Hash should be None after removal"
            print("✓ Removal verified")
        else:
            print(f"⚠️  Test image not found: {test_image}")
        
        # Test SIFT operations with BLOB storage
        print("\n--- Testing SIFT BLOB storage ---")
        
        # Create a dummy file for SIFT test
        dummy_sift_file = "test_dummy_image.jpg"
        with open(dummy_sift_file, 'w') as f:
            f.write("dummy")
        
        # Create realistic SIFT data
        # Keypoints: list of dicts
        test_keypoints = [
            {"pt": [10.5, 20.3], "size": 3.0, "angle": 45.0, "response": 0.5, "octave": 0},
            {"pt": [50.2, 60.1], "size": 4.0, "angle": 90.0, "response": 0.7, "octave": 1},
            {"pt": [100.0, 150.0], "size": 5.0, "angle": 180.0, "response": 0.8, "octave": 2},
        ]
        
        # Descriptors: uint8 NumPy array (3 keypoints × 128 dimensions)
        test_descriptors = np.random.randint(0, 256, (3, 128), dtype=np.uint8)
        original_dtype = test_descriptors.dtype
        original_shape = test_descriptors.shape
        
        # Save SIFT data
        cache.save_sift(dummy_sift_file, 500, 0.09, 9, test_keypoints, test_descriptors)
        print("✓ SIFT saved (with BLOB descriptors)")
        
        # Retrieve SIFT data
        retrieved_sift = cache.get_sift(dummy_sift_file, 500, 0.09, 9)
        assert retrieved_sift is not None, "SIFT not retrieved"
        
        retrieved_kp, retrieved_desc = retrieved_sift
        
        # Verify keypoints
        assert len(retrieved_kp) == len(test_keypoints), "Keypoint count mismatch"
        assert retrieved_kp[0]["pt"][0] == 10.5, "Keypoint coordinates mismatch"
        print("✓ Keypoints retrieved correctly")
        
        # Verify descriptors
        assert isinstance(retrieved_desc, np.ndarray), "Descriptors should be NumPy array"
        assert retrieved_desc.dtype == original_dtype, f"Dtype mismatch: {retrieved_desc.dtype} vs {original_dtype}"
        assert retrieved_desc.shape == original_shape, f"Shape mismatch: {retrieved_desc.shape} vs {original_shape}"
        assert np.array_equal(retrieved_desc, test_descriptors), "Descriptor data mismatch"
        print(f"✓ Descriptors retrieved correctly (dtype={retrieved_desc.dtype}, shape={retrieved_desc.shape})")
        
        # Verify BLOB storage is compact
        stats = cache.get_stats()
        db_size_mb = stats['database_size_mb']
        print(f"✓ Database size: {db_size_mb:.3f} MB for {stats['sift_entries']} SIFT entries")
        
        # Test clear_all
        total_before = cache.get_stats()['total_entries']
        cleared = cache.clear_all()
        total_after = cache.get_stats()['total_entries']
        assert total_after == 0, "Clear didn't remove all entries"
        print(f"✓ Clear all: removed {cleared} entries")
        
        # Test NumPy conversion round-trip
        print("\n--- Testing NumPy BLOB round-trip ---")
        
        # Test various NumPy dtypes
        for dtype in [np.uint8, np.float32, np.int16]:
            test_array = np.random.rand(10, 20).astype(dtype)
            blob = cache._numpy_to_blob(test_array)
            recovered = cache._blob_to_numpy(blob)
            assert recovered.dtype == dtype, f"dtype mismatch for {dtype}"
            assert np.allclose(recovered, test_array), f"data mismatch for {dtype}"
        
        print("✓ NumPy round-trip successful (uint8, float32, int16)")
        
        print("\n--- Testing file modification detection ---")
        
        # Create fresh cache
        cache = SQLiteCache(db_path=test_db)
        
        # Cache something
        cache.save_phash(dummy_sift_file, hash_size=16, hash_string="hash_v1")
        retrieved = cache.get_phash(dummy_sift_file, hash_size=16)
        assert retrieved == "hash_v1", "Initial cache failed"
        print("✓ Hash cached for test file")
        
        # Modify file
        import time
        time.sleep(0.1)
        with open(dummy_sift_file, 'a') as f:
            f.write("modified")
        
        # Try to retrieve - should be None due to modification
        retrieved_after_mod = cache.get_phash(dummy_sift_file, hash_size=16)
        assert retrieved_after_mod is None, "Cache should be invalid after file modification"
        print("✓ Stale cache detected and removed automatically")
        
    finally:
        # Clean up test files
        for f in [test_db, dummy_sift_file]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except:
                    pass
        # Clean up WAL files if they exist (sqlite creates these)
        for f in glob.glob(test_db + '*'):
            try:
                os.remove(f)
            except:
                pass

if __name__ == "__main__":
    try:
        test_sqlite_cache()
        print("\n✅ All tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
