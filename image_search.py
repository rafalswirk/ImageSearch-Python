import cv2
import os
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher
from image_file_provider import ImageFileProvider
from output_formatter import OutputFormatter
from image_visualizer import create_visualizer

# Configuration
INPUT_IMAGE = '1_ref.jpg'
DATA_DIR = 'data'
MATCHER_TYPE = 'phash'  # 'sift' or 'phash'
THRESHOLD_PERCENT = 20
TOP_K = 5


def main():
    """Main entry point for image search application."""
    # Check if input image exists
    if not os.path.exists(INPUT_IMAGE):
        print(f"Error: Could not find {INPUT_IMAGE}")
        return
    
    # Get all image files from data directory
    image_files = ImageFileProvider(DATA_DIR).get_image_paths()
    
    if not image_files:
        print(f"No images found in '{DATA_DIR}' directory")
        return
    
    print(f"Found {len(image_files)} image(s) to compare...")
    
    # Initialize matcher
    if MATCHER_TYPE == 'sift':
        matcher = SiftMatcher(
            nfeatures=500,
            contrast_threshold=0.09,
            edge_threshold=9,
            match_threshold_percent=THRESHOLD_PERCENT
        )
    else:  # phash
        matcher = PerceptualHashMatcher(hash_size=32, threshold=25)

    # Perform matching
    match_output = matcher.match(INPUT_IMAGE, image_files)
    
    # Set max_results from TOP_K configuration
    match_output.max_results = TOP_K
    
    # Display results using formatter
    formatter = OutputFormatter()
    formatter.print_results(match_output)
    
    # Interactive viewer for match results
    if len(match_output.results) > 0:
        # Create appropriate visualizer based on matcher type
        if MATCHER_TYPE == 'sift':
            # Check if SIFT features are available
            if match_output.metadata.get('input_descriptors') is not None:
                visualizer = create_visualizer('sift', matcher=matcher)
                visualizer.show_interactive(INPUT_IMAGE, match_output)
        elif MATCHER_TYPE == 'phash':
            visualizer = create_visualizer('phash')
            visualizer.show_interactive(INPUT_IMAGE, match_output)
        else:
            raise ValueError(f"Unknown matcher type for visualization: {MATCHER_TYPE}")


if __name__ == "__main__":
    main()
