import cv2
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher
from image_file_provider import ImageFileProvider
from output_formatter import OutputFormatter

# Configuration
INPUT_IMAGE = '1_ref.jpg'
DATA_DIR = 'data'
MATCHER_TYPE = 'phash'  # 'sift' or 'phash'
THRESHOLD_PERCENT = 20
TOP_K = 5


def main():
    """Main entry point for image search application."""
    # Load input image
    input_img = cv2.imread(INPUT_IMAGE)

    # Check if input image was loaded successfully
    if input_img is None:
        print(f"Error: Could not load {INPUT_IMAGE}")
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
    
    # Interactive viewer for SIFT matches
    if MATCHER_TYPE == 'sift':
        keypoints_input = match_output.metadata.get('input_keypoints')
        descriptors_input = match_output.metadata.get('input_descriptors')
        
        if descriptors_input is not None and len(match_output.results) > 0:
            print("\n" + "=" * 70)
            print("INTERACTIVE VIEWER")
            print("=" * 70)
            print("\nControls:")
            print("  Press 1-5: Jump to that match")
            print("  Press N (or Right Arrow): Next match")
            print("  Press P (or Left Arrow): Previous match")
            print("  Press Q or ESC: Quit\n")
            
            top_matches = match_output.get_top_results()
            current_idx = 0
            
            while True:
                match_result = top_matches[current_idx]
                
                print(f"\nShowing match #{current_idx + 1}/{len(top_matches)}: {match_result.name}")
                
                # Load the match image
                match_img = cv2.imread(match_result.path)
                
                if match_img is None:
                    print(f"  ✗ Error loading image for visualization")
                    break
                
                match_img, _ = matcher.resize_image(match_img)
                
                # Re-extract features for visualization
                kp_match, desc_match = matcher.extract_features(match_img)
                matches_vis = matcher.match_features(descriptors_input, desc_match)
                
                # Visualize
                img_matches = matcher.visualize_matches(
                    input_img, keypoints_input,
                    match_img, kp_match,
                    matches_vis, max_matches=50
                )
                
                # Resize to 800px width
                target_width = 800
                height, width = img_matches.shape[:2]
                aspect_ratio = height / width
                target_height = int(target_width * aspect_ratio)
                img_matches_resized = cv2.resize(img_matches, (target_width, target_height))
                
                cv2.imshow(f'Match #{current_idx + 1}: {match_result.name} ({match_result.score:.1f}%)', img_matches_resized)
                
                # Wait for key press
                key = cv2.waitKey(0) & 0xFF
                
                # Handle navigation
                if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                    break
                elif key == ord('n') or key == ord('N') or key == 83:  # N or Right Arrow
                    current_idx = (current_idx + 1) % len(top_matches)
                elif key == ord('p') or key == ord('P') or key == 81:  # P or Left Arrow
                    current_idx = (current_idx - 1) % len(top_matches)
                elif key >= ord('1') and key <= ord('5'):  # Numbers 1-5
                    idx = key - ord('1')
                    if idx < len(top_matches):
                        current_idx = idx
                
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
