"""
SQLite-based cache management for image matching.

Provides centralized, indexed caching of hash data with file validation.
Replaces scattered JSON cache files with a single SQLite database.

Supports:
- PHash: Text hash strings with file validation
- SIFT: JSON keypoints + BLOB descriptors (numpy arrays) for efficient binary storage
"""

import sqlite3
import json
import os
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import numpy as np
import io


class SQLiteCache:
    """Manage image hash caching using SQLite."""
    
    def __init__(self, db_path: str = "image_cache.db"):
        """
        Initialize SQLite cache.
        
        Args:
            db_path: Path to SQLite database file (default: image_cache.db in current dir)
        """
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """Initialize database schema if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # PHash cache table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS phash_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT UNIQUE NOT NULL,
                    hash_size INTEGER NOT NULL,
                    hash_string TEXT NOT NULL,
                    file_mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # SIFT cache table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sift_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create indices for faster lookups
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_phash_path_size 
                ON phash_cache(image_path, hash_size)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_sift_path_config 
                ON sift_cache(image_path, nfeatures, contrast_threshold, edge_threshold)
            ''')
            
            conn.commit()
    
    def _get_file_metadata(self, image_path: str) -> tuple:
        """
        Get file modification time and size.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (mtime, size) or (None, None) if file doesn't exist
        """
        if not os.path.exists(image_path):
            return None, None
        
        stat = os.stat(image_path)
        return stat.st_mtime, stat.st_size
    
    def _is_cache_valid(self, cached_mtime: float, cached_size: int, image_path: str) -> bool:
        """
        Check if cached data is still valid (file hasn't been modified).
        
        Args:
            cached_mtime: Modification time stored in cache
            cached_size: File size stored in cache
            image_path: Current image path
            
        Returns:
            True if cache is valid, False if file changed or doesn't exist
        """
        current_mtime, current_size = self._get_file_metadata(image_path)
        
        if current_mtime is None:
            return False
        
        # Check if file was modified
        return current_mtime == cached_mtime and current_size == cached_size
    
    # ==================== NumPy BLOB Conversion ====================
    
    @staticmethod
    def _numpy_to_blob(array: np.ndarray) -> bytes:
        """
        Convert NumPy array to BLOB bytes.
        
        Args:
            array: NumPy array (typically uint8 descriptors)
            
        Returns:
            Binary blob representation
        """
        if array is None:
            return None
        
        buffer = io.BytesIO()
        np.save(buffer, array)
        return buffer.getvalue()
    
    @staticmethod
    def _blob_to_numpy(blob: bytes) -> Optional[np.ndarray]:
        """
        Convert BLOB bytes back to NumPy array.
        
        Args:
            blob: Binary blob from database
            
        Returns:
            NumPy array or None if blob is invalid
        """
        if blob is None:
            return None
        
        try:
            buffer = io.BytesIO(blob)
            return np.load(buffer)
        except Exception:
            return None
    
    # ==================== PHash Methods ====================
    
    def get_phash(self, image_path: str, hash_size: int) -> Optional[str]:
        """
        Retrieve cached PHash for an image.
        
        Args:
            image_path: Path to image
            hash_size: Hash size parameter
            
        Returns:
            Hash string or None if not cached or cache is stale
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT hash_string, file_mtime, file_size 
                FROM phash_cache 
                WHERE image_path = ? AND hash_size = ?
            ''', (image_path, hash_size))
            
            row = cursor.fetchone()
            if row is None:
                return None
            
            hash_string, cached_mtime, cached_size = row
            
            # Validate cache hasn't gone stale
            if not self._is_cache_valid(cached_mtime, cached_size, image_path):
                self.remove_phash(image_path, hash_size)
                return None
            
            return hash_string
    
    def save_phash(self, image_path: str, hash_size: int, hash_string: str) -> bool:
        """
        Store PHash in cache.
        
        Args:
            image_path: Path to image
            hash_size: Hash size parameter
            hash_string: Hex string of hash
            
        Returns:
            True if saved successfully, False otherwise
        """
        file_mtime, file_size = self._get_file_metadata(image_path)
        
        if file_mtime is None:
            return False
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO phash_cache 
                    (image_path, hash_size, hash_string, file_mtime, file_size, updated_at)
                    VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (image_path, hash_size, hash_string, file_mtime, file_size))
                
                conn.commit()
                return True
        except Exception as e:
            print(f"Error saving PHash for {image_path}: {e}")
            return False
    
    def remove_phash(self, image_path: str, hash_size: Optional[int] = None) -> int:
        """
        Remove PHash cache entry.
        
        Args:
            image_path: Path to image
            hash_size: Specific hash size to remove, or None for all
            
        Returns:
            Number of rows deleted
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if hash_size is None:
                cursor.execute('DELETE FROM phash_cache WHERE image_path = ?', (image_path,))
            else:
                cursor.execute(
                    'DELETE FROM phash_cache WHERE image_path = ? AND hash_size = ?',
                    (image_path, hash_size)
                )
            
            conn.commit()
            return cursor.rowcount
    
    def get_phash_hash_sizes(self, image_path: str) -> List[int]:
        """
        Get all cached hash_sizes for a given image.
        
        Args:
            image_path: Path to image
            
        Returns:
            List of hash_sizes that have cached entries for this image
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT hash_size 
                FROM phash_cache 
                WHERE image_path = ?
            ''', (image_path,))
            
            rows = cursor.fetchall()
            return [row[0] for row in rows]
    
    # ==================== SIFT Methods ====================
    
    def get_sift(self, image_path: str, nfeatures: int, contrast_threshold: float, 
                 edge_threshold: int) -> Optional[Tuple[List[Dict], np.ndarray]]:
        """
        Retrieve cached SIFT keypoints and descriptors.
        
        Args:
            image_path: Path to image
            nfeatures: Number of features
            contrast_threshold: Contrast threshold
            edge_threshold: Edge threshold
            
        Returns:
            Tuple of (keypoints_list, descriptors_array) or None if not cached
            - keypoints_list: List of dicts with pt, size, angle, response, octave
            - descriptors_array: NumPy array (uint8, shape: n_keypoints x 128)
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT keypoints_json, descriptors_blob, file_mtime, file_size
                FROM sift_cache 
                WHERE image_path = ? AND nfeatures = ? 
                  AND contrast_threshold = ? AND edge_threshold = ?
            ''', (image_path, nfeatures, contrast_threshold, edge_threshold))
            
            row = cursor.fetchone()
            if row is None:
                return None
            
            kp_json, desc_blob, cached_mtime, cached_size = row
            
            # Validate cache hasn't gone stale
            if not self._is_cache_valid(cached_mtime, cached_size, image_path):
                self.remove_sift(image_path, nfeatures, contrast_threshold, edge_threshold)
                return None
            
            # Convert BLOB back to NumPy array
            descriptors = self._blob_to_numpy(desc_blob)
            if descriptors is None:
                return None
            
            # Parse keypoints JSON
            try:
                keypoints = json.loads(kp_json)
            except Exception:
                return None
            
            return (keypoints, descriptors)
    
    def save_sift(self, image_path: str, nfeatures: int, contrast_threshold: float,
                  edge_threshold: int, keypoints_list: List[Dict], 
                  descriptors_array: np.ndarray) -> bool:
        """
        Store SIFT keypoints and descriptors in cache.
        
        Args:
            image_path: Path to image
            nfeatures: Number of features
            contrast_threshold: Contrast threshold
            edge_threshold: Edge threshold
            keypoints_list: List of dicts with keypoint data
            descriptors_array: NumPy array of descriptors (typically uint8)
            
        Returns:
            True if saved successfully, False otherwise
        """
        file_mtime, file_size = self._get_file_metadata(image_path)
        
        if file_mtime is None:
            return False
        
        try:
            # Convert NumPy array to BLOB
            desc_blob = self._numpy_to_blob(descriptors_array)
            
            # Serialize keypoints to JSON
            kp_json = json.dumps(keypoints_list)
            
            # Determine descriptor dtype and shape for metadata
            dtype_str = str(descriptors_array.dtype)
            shape_str = json.dumps(list(descriptors_array.shape))
            
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO sift_cache 
                    (image_path, nfeatures, contrast_threshold, edge_threshold,
                     keypoints_json, descriptors_blob, descriptor_dtype, 
                     descriptor_shape, file_mtime, file_size, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (image_path, nfeatures, contrast_threshold, edge_threshold,
                      kp_json, desc_blob, dtype_str, shape_str, file_mtime, file_size))
                
                conn.commit()
                return True
        except Exception as e:
            print(f"Error saving SIFT cache for {image_path}: {e}")
            return False
    
    def remove_sift(self, image_path: str, nfeatures: Optional[int] = None,
                    contrast_threshold: Optional[float] = None, 
                    edge_threshold: Optional[int] = None) -> int:
        """
        Remove SIFT cache entry.
        
        Args:
            image_path: Path to image
            nfeatures: Specific nfeatures to remove, or None for all
            contrast_threshold: Specific contrast_threshold, or None for all
            edge_threshold: Specific edge_threshold, or None for all
            
        Returns:
            Number of rows deleted
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if nfeatures is None:
                cursor.execute('DELETE FROM sift_cache WHERE image_path = ?', (image_path,))
            else:
                cursor.execute('''
                    DELETE FROM sift_cache 
                    WHERE image_path = ? AND nfeatures = ? 
                      AND contrast_threshold = ? AND edge_threshold = ?
                ''', (image_path, nfeatures, contrast_threshold, edge_threshold))
            
            conn.commit()
            return cursor.rowcount
    
    # ==================== Management Methods ====================
    
    def get_cached_phash_paths(self, hash_size: int) -> List[str]:
        """
        Get all image paths with valid cached PHash entries for a specific hash size.
        
        Args:
            hash_size: Hash size parameter to filter by
            
        Returns:
            List of image paths that have valid cached entries
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT DISTINCT image_path, file_mtime, file_size 
                FROM phash_cache 
                WHERE hash_size = ?
            ''', (hash_size,))
            
            valid_paths = []
            for image_path, cached_mtime, cached_size in cursor.fetchall():
                # Only include paths where the cache is still valid and file exists
                if self._is_cache_valid(cached_mtime, cached_size, image_path):
                    valid_paths.append(image_path)
            
            return valid_paths
    
    def get_cached_sift_paths(self, nfeatures: int, contrast_threshold: float, 
                              edge_threshold: int) -> List[str]:
        """
        Get all image paths with valid cached SIFT entries for specific parameters.
        
        Args:
            nfeatures: Number of features
            contrast_threshold: Contrast threshold
            edge_threshold: Edge threshold
            
        Returns:
            List of image paths that have valid cached entries
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT DISTINCT image_path, file_mtime, file_size 
                FROM sift_cache 
                WHERE nfeatures = ? AND contrast_threshold = ? AND edge_threshold = ?
            ''', (nfeatures, contrast_threshold, edge_threshold))
            
            valid_paths = []
            for image_path, cached_mtime, cached_size in cursor.fetchall():
                # Only include paths where the cache is still valid and file exists
                if self._is_cache_valid(cached_mtime, cached_size, image_path):
                    valid_paths.append(image_path)
            
            return valid_paths
    
    def clear_all(self) -> int:
        """
        Clear entire cache database.
        
        Returns:
            Number of entries deleted
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM phash_cache')
            phash_count = cursor.rowcount
            cursor.execute('DELETE FROM sift_cache')
            sift_count = cursor.rowcount
            conn.commit()
            return phash_count + sift_count
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache stats
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT COUNT(*) FROM phash_cache')
            phash_count = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM sift_cache')
            sift_count = cursor.fetchone()[0]
            
            db_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            
            return {
                'phash_entries': phash_count,
                'sift_entries': sift_count,
                'total_entries': phash_count + sift_count,
                'database_size_mb': db_size / (1024 * 1024),
                'database_path': self.db_path
            }
    
    def validate_cache(self) -> Dict[str, Any]:
        """
        Validate cache and remove stale entries.
        
        Returns:
            Dictionary with validation results
        """
        stale_phash = 0
        stale_sift = 0
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Check PHash cache
            cursor.execute('SELECT image_path, hash_size, file_mtime, file_size FROM phash_cache')
            for image_path, hash_size, file_mtime, file_size in cursor.fetchall():
                if not self._is_cache_valid(file_mtime, file_size, image_path):
                    self.remove_phash(image_path, hash_size)
                    stale_phash += 1
            
            # Check SIFT cache
            cursor.execute('''
                SELECT image_path, nfeatures, contrast_threshold, edge_threshold, 
                       file_mtime, file_size FROM sift_cache
            ''')
            for (image_path, nfeatures, contrast_threshold, edge_threshold, 
                 file_mtime, file_size) in cursor.fetchall():
                if not self._is_cache_valid(file_mtime, file_size, image_path):
                    self.remove_sift(image_path, nfeatures, contrast_threshold, edge_threshold)
                    stale_sift += 1
        
        return {
            'stale_phash_entries_removed': stale_phash,
            'stale_sift_entries_removed': stale_sift,
            'total_stale_removed': stale_phash + stale_sift
        }
    
    def cleanup_missing_files(self) -> Dict[str, Any]:
        """
        Remove cache entries for images that no longer exist.
        
        Returns:
            Dictionary with cleanup results
        """
        removed_phash = 0
        removed_sift = 0
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Check PHash cache
            cursor.execute('SELECT DISTINCT image_path FROM phash_cache')
            for (image_path,) in cursor.fetchall():
                if not os.path.exists(image_path):
                    self.remove_phash(image_path)
                    removed_phash += 1
            
            # Check SIFT cache
            cursor.execute('SELECT DISTINCT image_path FROM sift_cache')
            for (image_path,) in cursor.fetchall():
                if not os.path.exists(image_path):
                    self.remove_sift(image_path)
                    removed_sift += 1
        
        return {
            'phash_entries_removed': removed_phash,
            'sift_entries_removed': removed_sift,
            'total_entries_removed': removed_phash + removed_sift
        }
    
    def close(self):
        """Close database connection (if needed)."""
        pass
