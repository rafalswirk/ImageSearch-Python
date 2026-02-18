"""
Cache management utilities for image matching.

Provides functions to generate and remove cache files for batch processing.
"""

import os
import glob
from pathlib import Path
from typing import List, Optional, Dict, Any
from phash_matcher import PerceptualHashMatcher
from sift_matcher import SiftMatcher


class CacheManager:
    """Manage cache generation and deletion for matchers."""
    
    @staticmethod
    def _get_image_files(directory: str) -> List[str]:
        """Get all image files in a directory recursively."""
        if not os.path.isdir(directory):
            raise ValueError(f"Directory not found: {directory}")
        
        images = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.dng', '.nef', '.pef')):
                    images.append(os.path.join(root, file))
        
        return sorted(images)
    
    @staticmethod
    def generate_phash_cache(directory: str, hash_size: int, threshold: int, verbose: bool = True) -> int:
        """
        Generate PHash cache files for all images in directory.
        
        Args:
            directory: Path to image directory
            hash_size: Hash size for PHash
            threshold: Threshold for PHash (not used for cache, but stored)
            verbose: Print progress
            
        Returns:
            Number of cache files created
        """
        images = CacheManager._get_image_files(directory)
        matcher = PerceptualHashMatcher(hash_size=hash_size, threshold=threshold)
        
        cached_count = 0
        if verbose:
            print(f"\n📦 Generating PHash cache (hash_size={hash_size}) for {len(images)} images...")
        
        for i, image_path in enumerate(images, 1):
            try:
                hash_obj = matcher.process_image(image_path, use_cache=True)
                if hash_obj is not None:
                    cached_count += 1
                    if verbose and i % 50 == 0:
                        print(f"   [{i}/{len(images)}] Processed {cached_count} images...")
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  Error processing {os.path.basename(image_path)}: {e}")
        
        if verbose:
            print(f"✓ PHash cache generated: {cached_count}/{len(images)} images")
        
        return cached_count
    
    @staticmethod
    def generate_sift_cache(directory: str, nfeatures: int, contrast_threshold: float, 
                           edge_threshold: int, verbose: bool = True) -> int:
        """
        Generate SIFT cache files for all images in directory.
        
        Args:
            directory: Path to image directory
            nfeatures: Maximum number of features to detect
            contrast_threshold: Filter weak features
            edge_threshold: Filter edge-like features
            verbose: Print progress
            
        Returns:
            Number of cache files created
        """
        images = CacheManager._get_image_files(directory)
        matcher = SiftMatcher(nfeatures=nfeatures, contrast_threshold=contrast_threshold, 
                            edge_threshold=edge_threshold)
        
        cached_count = 0
        if verbose:
            print(f"\n📦 Generating SIFT cache (nfeatures={nfeatures}, ct={contrast_threshold}, et={edge_threshold}) for {len(images)} images...")
        
        for i, image_path in enumerate(images, 1):
            try:
                kp, desc, _ = matcher.process_image(image_path, use_cache=True)
                if desc is not None:
                    cached_count += 1
                    if verbose and i % 50 == 0:
                        print(f"   [{i}/{len(images)}] Processed {cached_count} images...")
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  Error processing {os.path.basename(image_path)}: {e}")
        
        if verbose:
            print(f"✓ SIFT cache generated: {cached_count}/{len(images)} images")
        
        return cached_count
    
    @staticmethod
    def remove_cache(directory: str, matcher_type: str = 'both', verbose: bool = True) -> int:
        """
        Remove cache files from directory.
        
        Args:
            directory: Path to image directory
            matcher_type: 'phash', 'sift', or 'both'
            verbose: Print progress
            
        Returns:
            Number of cache files removed
        """
        images = CacheManager._get_image_files(directory)
        
        removed_count = 0
        if verbose:
            print(f"\n🗑️  Removing cache files from {directory}...")
        
        for i, image_path in enumerate(images, 1):
            base_path = os.path.splitext(image_path)[0]
            
            # Remove PHash cache files (pattern: _phash_size*.json and _phash.json)
            if matcher_type in ['phash', 'both']:
                # Remove newer format: _phash_size*.json
                phash_files = glob.glob(base_path + '_phash_size*.json')
                for cache_file in phash_files:
                    try:
                        os.remove(cache_file)
                        removed_count += 1
                    except Exception as e:
                        if verbose:
                            print(f"   ⚠️  Error removing {cache_file}: {e}")
                
                # Remove legacy format: _phash.json
                legacy_phash = base_path + '_phash.json'
                if os.path.exists(legacy_phash):
                    try:
                        os.remove(legacy_phash)
                        removed_count += 1
                    except Exception as e:
                        if verbose:
                            print(f"   ⚠️  Error removing {legacy_phash}: {e}")
            
            # Remove SIFT cache files
            if matcher_type in ['sift', 'both']:
                # SIFT keypoints: .json (but not _phash_size*.json)
                sift_json = base_path + '.json'
                if os.path.exists(sift_json):
                    try:
                        os.remove(sift_json)
                        removed_count += 1
                    except Exception as e:
                        if verbose:
                            print(f"   ⚠️  Error removing {sift_json}: {e}")
                
                # SIFT descriptors: _desc.npy
                sift_desc = base_path + '_desc.npy'
                if os.path.exists(sift_desc):
                    try:
                        os.remove(sift_desc)
                        removed_count += 1
                    except Exception as e:
                        if verbose:
                            print(f"   ⚠️  Error removing {sift_desc}: {e}")
            
            if verbose and i % 100 == 0:
                print(f"   [{i}/{len(images)}] Processing...")
        
        if verbose:
            print(f"✓ Cache cleanup complete: {removed_count} files removed")
        
        return removed_count
    
    @staticmethod
    def get_cache_stats(directory: str) -> Dict[str, Any]:
        """
        Get statistics about cache files in directory.
        
        Args:
            directory: Path to image directory
            
        Returns:
            Dictionary with cache statistics
        """
        images = CacheManager._get_image_files(directory)
        
        phash_cache = 0
        sift_keypoint_cache = 0
        sift_desc_cache = 0
        
        for image_path in images:
            base_path = os.path.splitext(image_path)[0]
            
            # Check for PHash cache files (pattern: _phash_size*.json)
            if glob.glob(base_path + '_phash_size*.json'):
                phash_cache += 1
            
            # Check for SIFT keypoints (but exclude phash files)
            if os.path.exists(base_path + '.json') and not glob.glob(base_path + '_phash_size*.json'):
                sift_keypoint_cache += 1
            
            # Check for SIFT descriptors
            if os.path.exists(base_path + '_desc.npy'):
                sift_desc_cache += 1
        
        return {
            'total_images': len(images),
            'phash_cache_files': phash_cache,
            'sift_keypoint_cache_files': sift_keypoint_cache,
            'sift_desc_cache_files': sift_desc_cache,
            'cache_coverage_percent': (phash_cache + sift_keypoint_cache) / len(images) * 100 if images else 0
        }
