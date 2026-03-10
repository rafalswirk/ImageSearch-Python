import imagehash
from PIL import Image
import os
import json
import rawpy
import io
from joblib import Parallel, delayed
from matcher_interface import ImageMatcher
from match_result import MatchResult, MatchOutput


class PerceptualHashMatcher(ImageMatcher):
    """Image matcher using perceptual hashing - fast and robust for photos of prints."""
    
    RAW_EXTENSIONS = {'.dng', '.pef', '.nef', '.DNG', '.PEF', '.NEF'}
    
    def __init__(self, hash_size: int, threshold: int, sqlite_cache=None):
        """
        Initialize perceptual hash matcher.
        
        Args:
            hash_size: Size of the hash (larger = more precise, slower)
            threshold: Maximum hash distance to consider a match (lower = stricter)
            sqlite_cache: Optional SQLiteCache instance for caching (default: None, uses JSON)
        """
        self.hash_size = hash_size
        self.threshold = threshold
        self.sqlite_cache = sqlite_cache
    
    def _load_image(self, image_path):
        """
        Load image, handling both regular images and RAW files.
        
        Args:
            image_path: Path to the image
            
        Returns:
            PIL.Image: Loaded image or None
        """
        ext = os.path.splitext(image_path)[1]
        
        # Handle RAW files by extracting embedded preview
        if ext in self.RAW_EXTENSIONS:
            try:
                with rawpy.imread(image_path) as raw:
                    # Try to extract the embedded JPEG preview (faster than processing RAW)
                    try:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            # Convert JPEG bytes to PIL Image
                            img = Image.open(io.BytesIO(thumb.data))
                            return img
                    except:
                        pass
                    
                    # Fallback: process RAW to RGB (slower but more reliable)
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True)
                    img = Image.fromarray(rgb)
                    return img
            except Exception as e:
                print(f"Error loading RAW file {image_path}: {e}")
                return None
        else:
            # Regular image file
            try:
                return Image.open(image_path)
            except Exception as e:
                print(f"Error loading image {image_path}: {e}")
                return None
    
    def compute_hash(self, image_path):
        """
        Compute perceptual hash for an image.
        
        Args:
            image_path: Path to the image
            
        Returns:
            ImageHash: Perceptual hash object
        """
        try:
            img = self._load_image(image_path)
            if img is None:
                return None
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
        hash_file = base_path + f'_phash_size{self.hash_size}.json'
        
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
        hash_file = base_path + f'_phash_size{self.hash_size}.json'
        
        if not os.path.exists(hash_file):
            return None
        
        try:
            with open(hash_file, 'r') as f:
                hash_data = json.load(f)
            
            # Validate that the cached hash was computed with the same hash_size
            if hash_data['hash_size'] != self.hash_size:
                return None
            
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
    
    def _validate_cache_hash_size(self, image_path):
        """
        Validate that cached hash_size matches current configuration.
        Raises ValueError if mismatch is detected.
        
        Args:
            image_path: Path to image
            
        Raises:
            ValueError: If cached hash_size doesn't match current hash_size
        """
        if self.sqlite_cache is not None:
            # Check SQLite cache
            cached_sizes = self.sqlite_cache.get_phash_hash_sizes(image_path)
            if cached_sizes:
                mismatches = [size for size in cached_sizes if size != self.hash_size]
                if mismatches:
                    raise ValueError(
                        f"Cache hash_size mismatch for '{image_path}': "
                        f"cached={mismatches[0]}, configured={self.hash_size}. "
                        f"Use --cache-all to rebuild cache with correct hash_size."
                    )
        else:
            # Check JSON cache
            base_path = os.path.splitext(image_path)[0]
            import glob
            cache_files = glob.glob(base_path + '_phash_size*.json')
            for cache_file in cache_files:
                # Extract hash_size from filename
                try:
                    with open(cache_file, 'r') as f:
                        cached_data = json.load(f)
                        cached_size = cached_data.get('hash_size')
                        if cached_size and cached_size != self.hash_size:
                            raise ValueError(
                                f"Cache hash_size mismatch for '{image_path}': "
                                f"cached={cached_size}, configured={self.hash_size}. "
                                f"Use --cleanup-cache phash to remove old cache files."
                            )
                except:
                    pass
    
    def process_image(self, image_path, use_cache=True):
        """
        Process an image and return its hash.
        
        Args:
            image_path: Path to the image
            use_cache: Whether to use cached hash
            
        Returns:
            ImageHash or None
            
        Raises:
            ValueError: If cached hash_size doesn't match current configuration
        """
        # Validate cache hash_size before loading
        if use_cache:
            self._validate_cache_hash_size(image_path)
        
        # Try to load from cache
        if use_cache:
            # Check SQLite cache first if available
            if self.sqlite_cache is not None:
                hash_string = self.sqlite_cache.get_phash(image_path, self.hash_size)
                if hash_string is not None:
                    return imagehash.hex_to_hash(hash_string)
            else:
                # Fall back to JSON cache
                base_path = os.path.splitext(image_path)[0]
                hash_obj = self.load_hash(base_path)
                if hash_obj is not None:
                    return hash_obj
        
        # Compute hash
        hash_obj = self.compute_hash(image_path)
        
        # Save to cache
        if use_cache and hash_obj is not None:
            if self.sqlite_cache is not None:
                # Save to SQLite cache
                self.sqlite_cache.save_phash(image_path, self.hash_size, str(hash_obj))
            else:
                # Save to JSON cache
                base_path = os.path.splitext(image_path)[0]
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

    def _process_single_image(self, img_path, input_hash, use_cache):
        """
        Process a single image for matching (helper for parallel processing).
        
        Args:
            img_path: Path to the image to process
            input_hash: Hash of the input image to compare against
            use_cache: Whether to use cached hashes
            
        Returns:
            tuple: (MatchResult or None, error_dict or None)
        """
        try:
            img_hash = self.process_image(img_path, use_cache=use_cache)

            if img_hash is not None:
                distance = self.compare_hashes(input_hash, img_hash)
                score = self.calculate_match_score(distance)

                result = MatchResult(
                    name=os.path.basename(img_path),
                    path=img_path,
                    score=score,
                    details={'distance': distance}
                )
                return (result, None)
            return (None, None)
        except Exception as e:
            return (None, {'path': img_path, 'error': str(e)})

    def match(self, image_to_match, image_paths, use_cache=True, use_parallel=False):
        input_hash = self.process_image(image_to_match, use_cache=False)
        if input_hash is None:
            return MatchOutput(
                results=[],
                input_image=image_to_match,
                matcher_type='phash',
                total_compared=len(image_paths),
                errors=[{'path': image_to_match, 'error': 'Could not compute hash for input image'}],
                metadata={'hash_size': self.hash_size, 'threshold': self.threshold}
            )

        # Process images
        results = []
        errors = []
        
        if use_parallel:
            # Process images in parallel using joblib (using all available cores)
            n_jobs = max(1, os.cpu_count())
            #n_jobs = max(1, 8)  # For testing, limit to 8 threads to avoid excessive resource usage
            parallel_results = Parallel(n_jobs=n_jobs, backend='loky')(
                delayed(self._process_single_image)(img_path, input_hash, use_cache)
                for img_path in image_paths
            )
            for result, error in parallel_results:
                if result is not None:
                    results.append(result)
                if error is not None:
                    errors.append(error)
        else:
            # Process images sequentially
            for img_path in image_paths:
                result, error = self._process_single_image(img_path, input_hash, use_cache)
                if result is not None:
                    results.append(result)
                if error is not None:
                    errors.append(error)

        return MatchOutput(
            results=results,
            input_image=image_to_match,
            matcher_type='phash',
            total_compared=len(image_paths),
            errors=errors,
            metadata={'hash_size': self.hash_size, 'threshold': self.threshold}
        )
