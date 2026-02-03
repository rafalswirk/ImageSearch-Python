import imagehash
from PIL import Image
import os
import json


class PerceptualHashMatcher:
    """Image matcher using perceptual hashing - fast and robust for photos of prints."""
    
    def __init__(self, hash_size=16, threshold=15):
        """
        Initialize perceptual hash matcher.
        
        Args:
            hash_size: Size of the hash (larger = more precise, slower)
            threshold: Maximum hash distance to consider a match (lower = stricter)
        """
        self.hash_size = hash_size
        self.threshold = threshold
    
    def compute_hash(self, image_path):
        """
        Compute perceptual hash for an image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            ImageHash: Perceptual hash object
        """
        try:
            img = Image.open(image_path)
            return imagehash.phash(img, hash_size=self.hash_size)
        except Exception as e:
            print(f"Error computing hash for {image_path}: {e}")
            return None
    
    def save_hash(self, hash_obj, base_path):
        """
        Save hash to cache file.
        
        Args:
            hash_obj: ImageHash object
            base_path: Base file path (without extension)
        """
        hash_file = base_path + '_phash.json'
        
        hash_data = {
            'hash': str(hash_obj),
            'hash_size': self.hash_size
        }
        
        with open(hash_file, 'w') as f:
            json.dump(hash_data, f)
        
        return hash_file
    
    def load_hash(self, base_path):
        """
        Load hash from cache file.
        
        Args:
            base_path: Base file path (without extension)
            
        Returns:
            ImageHash or None
        """
        hash_file = base_path + '_phash.json'
        
        if not os.path.exists(hash_file):
            return None
        
        try:
            with open(hash_file, 'r') as f:
                hash_data = json.load(f)
            
            return imagehash.hex_to_hash(hash_data['hash'])
        except Exception:
            return None
    
    def compare_hashes(self, hash1, hash2):
        """
        Compare two hashes and return distance.
        
        Args:
            hash1: First ImageHash
            hash2: Second ImageHash
            
        Returns:
            int: Hamming distance (0 = identical, larger = more different)
        """
        if hash1 is None or hash2 is None:
            return float('inf')
        return hash1 - hash2
    
    def calculate_match_score(self, distance):
        """
        Calculate match score as percentage (0-100).
        
        Args:
            distance: Hamming distance between hashes
            
        Returns:
            float: Match percentage (100 = identical, 0 = completely different)
        """
        max_distance = self.hash_size * self.hash_size
        if distance >= max_distance:
            return 0.0
        return ((max_distance - distance) / max_distance) * 100
    
    def is_match(self, distance):
        """Check if distance indicates a match."""
        return distance <= self.threshold
    
    def process_image(self, image_path, use_cache=True):
        """
        Process an image and return its hash.
        
        Args:
            image_path: Path to the image
            use_cache: Whether to use cached hash
            
        Returns:
            ImageHash or None
        """
        base_path = os.path.splitext(image_path)[0]
        
        # Try to load from cache
        if use_cache:
            hash_obj = self.load_hash(base_path)
            if hash_obj is not None:
                return hash_obj
        
        # Compute hash
        hash_obj = self.compute_hash(image_path)
        
        # Save to cache
        if use_cache and hash_obj is not None:
            self.save_hash(hash_obj, base_path)
        
        return hash_obj
    
    def batch_process(self, image_paths, use_cache=True):
        """
        Process multiple images and return their hashes.
        
        Args:
            image_paths: List of image paths
            use_cache: Whether to use cached hashes
            
        Returns:
            dict: Dictionary mapping image paths to hashes
        """
        hashes = {}
        for path in image_paths:
            hash_obj = self.process_image(path, use_cache)
            if hash_obj is not None:
                hashes[path] = hash_obj
        return hashes
