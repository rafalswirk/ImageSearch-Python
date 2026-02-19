import cv2
import os
import argparse
import glob
import json
import numpy as np
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher
from image_file_provider import ImageFileProvider
from output_formatter import OutputFormatter
from image_visualizer import create_visualizer
from cache_manager import CacheManager
from sqlite_cache import SQLiteCache
from image_utils import imread_unicode
import imagehash


# Configuration
INPUT_IMAGE = '1_ref.jpg'
DATA_DIR = 'data'
MATCHER_TYPE = 'phash'  # 'sift' or 'phash'
THRESHOLD_PERCENT = 20
TOP_K = 5
CACHE_BACKEND = 'json'  # 'json' or 'sqlite'
CACHE_DB_PATH = 'image_cache.db'
CONFIG_FILE = 'matcher_config.json'


def load_config(config_file=CONFIG_FILE):
    """
    Load matcher configuration from JSON file.
    
    Args:
        config_file: Path to config JSON file
        
    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️  Config file not found: {config_file}, using defaults")
        return {
            'phash': {'hash_size': 10, 'threshold': 12},
            'sift': {
                'nfeatures': 500,
                'contrast_threshold': 0.09,
                'edge_threshold': 9,
                'match_threshold_percent': 20
            },
            'cache': {'default_backend': 'json', 'sqlite_db_path': 'image_cache.db'}
        }
    except Exception as e:
        print(f"⚠️  Error loading config file: {e}, using defaults")
        return {
            'phash': {'hash_size': 10, 'threshold': 12},
            'sift': {
                'nfeatures': 500,
                'contrast_threshold': 0.09,
                'edge_threshold': 9,
                'match_threshold_percent': 20
            },
            'cache': {'default_backend': 'json', 'sqlite_db_path': 'image_cache.db'}
        }


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Image search using perceptual hashing or SIFT features',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default=INPUT_IMAGE,
        help='Path to input image'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=DATA_DIR,
        help='Directory containing images to search'
    )
    
    parser.add_argument(
        '--matcher',
        type=str,
        choices=['sift', 'phash'],
        default=MATCHER_TYPE,
        help='Matcher type to use'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=TOP_K,
        help='Number of top matches to display'
    )
    
    parser.add_argument(
        '--threshold',
        type=int,
        default=THRESHOLD_PERCENT,
        help='Match threshold percentage (for SIFT)'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Enable interactive visualization of matches'
    )
    
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Disable interactive visualization (default)'
    )
    
    parser.add_argument(
        '--cleanup-cache',
        type=str,
        choices=['phash', 'sift', 'both'],
        default=None,
        help='Clean up cached matching data (phash hash files, sift feature files) from data directory and exit'
    )
    
    parser.add_argument(
        '--cache-stats',
        action='store_true',
        help='Show cache statistics for data directory and exit'
    )
    
    parser.add_argument(
        '--cache-backend',
        type=str,
        choices=['json', 'sqlite'],
        default=CACHE_BACKEND,
        help='Cache backend to use (json=legacy, sqlite=new, faster)'
    )
    
    parser.add_argument(
        '--cache-db',
        type=str,
        default=CACHE_DB_PATH,
        help='SQLite database path (for SQLite backend)'
    )
    
    parser.add_argument(
        '--cache-all',
        action='store_true',
        help='Cache all images in data directory and exit'
    )
    
    parser.add_argument(
        '--cache-validate',
        action='store_true',
        help='Validate and clean SQLite cache (removes stale/missing entries)'
    )
    
    return parser.parse_args()


def _cache_with_json(image_files: list, matcher_type: str) -> int:
    """Cache images using JSON backend."""
    # Determine data directory from first image
    if not image_files:
        return 0
    
    # Load config for proper parameters
    config = load_config()
    
    data_dir = os.path.dirname(os.path.commonprefix(image_files))
    
    if matcher_type == 'phash':
        phash_config = config.get('phash', {})
        hash_size = phash_config.get('hash_size', 10)
        threshold = phash_config.get('threshold', 12)
        return CacheManager.generate_phash_cache(data_dir, hash_size=hash_size, threshold=threshold, verbose=True)
    else:
        sift_config = config.get('sift', {})
        nfeatures = sift_config.get('nfeatures', 500)
        return CacheManager.generate_sift_cache(data_dir, nfeatures=nfeatures, verbose=True)


def _cache_with_sqlite(image_files: list, matcher_type: str, cache_db_path: str) -> int:
    """Cache images using SQLite backend."""
    sqlite_cache = SQLiteCache(db_path=cache_db_path)
    cached_count = 0
    
    # Load config for proper parameters
    config = load_config()
    
    if matcher_type == 'phash':
        phash_config = config.get('phash', {})
        hash_size = phash_config.get('hash_size', 10)
        threshold = phash_config.get('threshold', 12)
        matcher = PerceptualHashMatcher(hash_size=hash_size, threshold=threshold)
        for i, image_path in enumerate(image_files, 1):
            try:
                hash_obj = matcher.compute_hash(image_path)
                if hash_obj:
                    sqlite_cache.save_phash(image_path, hash_size, str(hash_obj))
                    cached_count += 1
                    if i % 50 == 0 or i == 1:
                        print(f"   [{i}/{len(image_files)}] Cached {cached_count} images...")
            except Exception as e:
                print(f"   ⚠️  Error caching {os.path.basename(image_path)}: {e}")
    else:
        # SIFT caching
        sift_config = config.get('sift', {})
        nfeatures = sift_config.get('nfeatures', 500)
        contrast_threshold = sift_config.get('contrast_threshold', 0.09)
        edge_threshold = sift_config.get('edge_threshold', 9)
        match_threshold_percent = sift_config.get('match_threshold_percent', 20)
        matcher = SiftMatcher(
            nfeatures=nfeatures,
            contrast_threshold=contrast_threshold,
            edge_threshold=edge_threshold,
            match_threshold_percent=match_threshold_percent
        )
        for i, image_path in enumerate(image_files, 1):
            try:
                img = imread_unicode(image_path)
                if img is None:
                    continue
                
                kp, desc, _ = matcher.process_image(image_path, use_cache=False)
                if desc is not None:
                    import numpy as np
                    kp_list = [
                        {
                            'pt': [float(k.pt[0]), float(k.pt[1])],
                            'size': float(k.size),
                            'angle': float(k.angle),
                            'response': float(k.response),
                            'octave': int(k.octave)
                        }
                        for k in kp
                    ]
                    sqlite_cache.save_sift(image_path, 500, 0.09, 9, kp_list, desc)
                    cached_count += 1
                    if i % 50 == 0 or i == 1:
                        print(f"   [{i}/{len(image_files)}] Cached {cached_count} images...")
            except Exception as e:
                print(f"   ⚠️  Error caching {os.path.basename(image_path)}: {e}")
    
    return cached_count


def main():
    """Main entry point for image search application."""
    args = parse_arguments()
    
    # Use arguments or fall back to config
    data_dir = args.data_dir
    matcher_type = args.matcher
    cache_backend = args.cache_backend
    cache_db_path = args.cache_db
    
    # Handle cache validation (cleanup stale/missing entries)
    if args.cache_validate:
        if cache_backend == 'sqlite':
            print(f"🔍 Validating SQLite cache: {cache_db_path}\n")
            try:
                sqlite_cache = SQLiteCache(db_path=cache_db_path)
                
                validation = sqlite_cache.validate_cache()
                print(f"   Stale PHash entries removed: {validation['stale_phash_entries_removed']}")
                print(f"   Stale SIFT entries removed: {validation['stale_sift_entries_removed']}")
                
                cleanup = sqlite_cache.cleanup_missing_files()
                print(f"   Missing PHash entries removed: {cleanup['phash_entries_removed']}")
                print(f"   Missing SIFT entries removed: {cleanup['sift_entries_removed']}")
                
                stats = sqlite_cache.get_stats()
                print(f"\n✓ Cache validation complete")
                print(f"   Remaining entries: {stats['total_entries']}")
                print(f"   Database size: {stats['database_size_mb']:.3f} MB")
            except Exception as e:
                print(f"❌ Error validating cache: {e}")
                return 1
        else:
            print("⚠️  Cache validation only supported for SQLite backend")
        return 0
    
    # Handle cache building
    if args.cache_all:
        print(f"📦 Caching all images from: {data_dir}")
        print(f"   Backend: {cache_backend}")
        print(f"   Matcher: {matcher_type}\n")
        
        try:
            image_files = ImageFileProvider(data_dir).get_image_paths()
            if not image_files:
                print(f"⚠️  No images found in '{data_dir}'")
                return 0
            
            if cache_backend == 'sqlite':
                cached = _cache_with_sqlite(image_files, matcher_type, cache_db_path)
            else:
                cached = _cache_with_json(image_files, matcher_type)
            
            print(f"✓ Caching complete: {cached}/{len(image_files)} images cached")
        except Exception as e:
            print(f"❌ Error caching images: {e}")
            import traceback
            traceback.print_exc()
            return 1
        return 0
    
    # Handle cache stats
    if args.cache_stats:
        print(f"📊 Cache Statistics\n")
        try:
            if cache_backend == 'sqlite':
                sqlite_cache = SQLiteCache(db_path=cache_db_path)
                stats = sqlite_cache.get_stats()
                print(f"   PHash entries: {stats['phash_entries']}")
                print(f"   SIFT entries: {stats['sift_entries']}")
                print(f"   Total entries: {stats['total_entries']}")
                print(f"   Database size: {stats['database_size_mb']:.3f} MB")
                print(f"   Database path: {stats['database_path']}")
            else:
                stats = CacheManager.get_cache_stats(data_dir)
                print(f"   Total images: {stats['total_images']}")
                print(f"   PHash cache files: {stats['phash_cache_files']}")
                print(f"   SIFT keypoint cache files: {stats['sift_keypoint_cache_files']}")
                print(f"   SIFT descriptor cache files: {stats['sift_desc_cache_files']}")
                print(f"   Cache coverage: {stats['cache_coverage_percent']:.1f}%")
        except Exception as e:
            print(f"❌ Error getting cache stats: {e}")
            return 1
        return 0
    
    # Handle cache cleanup
    if args.cleanup_cache:
        print(f"🧹 Cleaning up {args.cleanup_cache} cache from: {data_dir}")
        try:
            CacheManager.remove_cache(data_dir, matcher_type=args.cleanup_cache)
            print(f"✓ Cache cleanup completed!")
        except Exception as e:
            print(f"❌ Error cleaning up cache: {e}")
            import traceback
            traceback.print_exc()
            return 1
        return 0
    
    # Determine visualization setting (--visualize takes precedence over --no-visualize)
    enable_visualization = args.visualize and not args.no_visualize
    
    # Use arguments or fall back to config
    input_image = args.input
    top_k = args.top_k
    threshold_percent = args.threshold
    
    # Check if input image exists
    if not os.path.exists(input_image):
        print(f"Error: Could not find {input_image}")
        return
    
    # Load configuration
    config = load_config()
    
    # Initialize SQLite cache if using sqlite backend
    sqlite_cache = None
    if cache_backend == 'sqlite':
        sqlite_cache = SQLiteCache(db_path=cache_db_path)
    
    # Get image files - prefer cached paths from database when available
    image_files = None
    
    if sqlite_cache is not None:
        # Try to get cached image paths from database
        if matcher_type == 'sift':
            sift_config = config.get('sift', {})
            nfeatures = sift_config.get('nfeatures', 500)
            contrast_threshold = sift_config.get('contrast_threshold', 0.09)
            edge_threshold = sift_config.get('edge_threshold', 9)
            image_files = sqlite_cache.get_cached_sift_paths(
                nfeatures, contrast_threshold, edge_threshold
            )
            if image_files:
                print(f"Using {len(image_files)} cached image(s) from database...")
        else:  # phash
            phash_config = config.get('phash', {})
            hash_size = phash_config.get('hash_size', 10)
            image_files = sqlite_cache.get_cached_phash_paths(hash_size)
            if image_files:
                print(f"Using {len(image_files)} cached image(s) from database...")
    
    # Fall back to filesystem scan if no cached paths available
    if not image_files:
        image_files = ImageFileProvider(data_dir).get_image_paths()
        print(f"Scanning filesystem: found {len(image_files)} image(s) to compare...")
    
    if not image_files:
        print(f"No images found in '{data_dir}' directory or cache")
        return
    
    # Initialize matcher with config values
    if matcher_type == 'sift':
        sift_config = config.get('sift', {})
        matcher = SiftMatcher(
            nfeatures=sift_config.get('nfeatures', 500),
            contrast_threshold=sift_config.get('contrast_threshold', 0.09),
            edge_threshold=sift_config.get('edge_threshold', 9),
            match_threshold_percent=threshold_percent
        )
    else:  # phash
        phash_config = config.get('phash', {})
        matcher = PerceptualHashMatcher(
            hash_size=phash_config.get('hash_size', 10), 
            threshold=phash_config.get('threshold', 12), 
            sqlite_cache=sqlite_cache
        )

    # Perform matching
    match_output = matcher.match(input_image, image_files)
    
    # Set max_results from top_k parameter
    match_output.max_results = top_k
    
    # Display results using formatter
    formatter = OutputFormatter()
    formatter.print_results(match_output)
    
    # Interactive viewer for match results (only if enabled)
    if enable_visualization and len(match_output.results) > 0:
        # Create appropriate visualizer based on matcher type
        if matcher_type == 'sift':
            # Check if SIFT features are available
            if match_output.metadata.get('input_descriptors') is not None:
                visualizer = create_visualizer('sift', matcher=matcher)
                visualizer.show_interactive(input_image, match_output)
        elif matcher_type == 'phash':
            visualizer = create_visualizer('phash')
            visualizer.show_interactive(input_image, match_output)
        else:
            raise ValueError(f"Unknown matcher type for visualization: {matcher_type}")


if __name__ == "__main__":
    main()
