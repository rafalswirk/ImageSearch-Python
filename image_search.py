import cv2
import os
import argparse
import glob
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher
from image_file_provider import ImageFileProvider
from output_formatter import OutputFormatter
from image_visualizer import create_visualizer
from cache_manager import CacheManager

# Configuration
INPUT_IMAGE = '1_ref.jpg'
DATA_DIR = 'data'
MATCHER_TYPE = 'phash'  # 'sift' or 'phash'
THRESHOLD_PERCENT = 20
TOP_K = 5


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
    
    return parser.parse_args()


def main():
    """Main entry point for image search application."""
    args = parse_arguments()
    
    # Use arguments or fall back to config
    data_dir = args.data_dir
    matcher_type = args.matcher
    
    # Handle cache stats
    if args.cache_stats:
        print(f"📊 Cache Statistics for: {data_dir}\n")
        try:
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
    
    # Get all image files from data directory
    image_files = ImageFileProvider(data_dir).get_image_paths()
    
    if not image_files:
        print(f"No images found in '{data_dir}' directory")
        return
    
    print(f"Found {len(image_files)} image(s) to compare...")
    
    # Initialize matcher
    if matcher_type == 'sift':
        matcher = SiftMatcher(
            nfeatures=500,
            contrast_threshold=0.09,
            edge_threshold=9,
            match_threshold_percent=threshold_percent
        )
    else:  # phash
        matcher = PerceptualHashMatcher(hash_size=10, threshold=12)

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
