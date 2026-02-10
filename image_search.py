import cv2
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher
from image_file_provider import ImageFileProvider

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
    
    print(f"Using {MATCHER_TYPE.upper()} matcher")
    print(f"Input image: {INPUT_IMAGE}")
    print("=" * 70)
    
    # Get all image files from data directory
    image_files = ImageFileProvider(DATA_DIR).get_image_paths()
    
    if not image_files:
        print(f"No images found in '{DATA_DIR}' directory")
        return
    
    print(f"Found {len(image_files)} image(s) to compare\n")
    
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

    match_output = matcher.match(INPUT_IMAGE, image_files)
    if match_output.get('error'):
        print(match_output['error'])
        return

    results = match_output.get('results', [])
    errors = match_output.get('errors', [])

    if MATCHER_TYPE == 'sift':
        keypoints_input = match_output.get('input_keypoints')
        descriptors_input = match_output.get('input_descriptors')
        match_threshold = match_output.get('match_threshold')

        print(f"Input image keypoints: {len(keypoints_input)}")
        print(f"Match threshold: {THRESHOLD_PERCENT}% ({match_threshold} matches)\n")

        for idx, match in enumerate(results, 1):
            print(f"[{idx}/{len(results)}] Processing: {match['name']}...")
            status = "✓ MATCHED" if match['matches'] >= match_threshold else "✗ NO MATCH"
            print(f"  Status: {status}")
            print(f"  Matches: {match['matches']} ({match['score']:.1f}%)")
            print(f"  Keypoints: {match['keypoints']}\n")

    else:  # phash
        print("Input image hash computed\n")

        for idx, match in enumerate(results, 1):
            print(f"[{idx}/{len(results)}] Processing: {match['name']}...")
            status = "✓ MATCHED" if matcher.is_match(match['distance']) else "✗ NO MATCH"
            print(f"  Status: {status}")
            print(f"  Distance: {match['distance']}")
            print(f"  Score: {match['score']:.1f}%\n")

    for error_info in errors:
        print(f"  ✗ Error: {error_info['error']} ({error_info['path']})\n")

    if MATCHER_TYPE == 'sift':
        results.sort(key=lambda x: x['matches'], reverse=True)
    else:
        results.sort(key=lambda x: x['score'], reverse=True)
    
    # Display results
    if not results:
        print("\nNo valid comparisons were made")
        return
    
    top_matches = results[:TOP_K]
    
    print("=" * 70)
    print(f"TOP {len(top_matches)} BEST MATCHES")
    print("=" * 70)
    
    for i, match in enumerate(top_matches, 1):
        print(f"\n{i}. {match['name']}")
        print(f"   Path: {match['path']}")
        print(f"   Score: {match['score']:.1f}%")
    
    # Interactive viewer for SIFT matches
    if MATCHER_TYPE == 'sift' and descriptors_input is not None:
        print("\n" + "=" * 70)
        print("INTERACTIVE VIEWER")
        print("=" * 70)
        print("\nControls:")
        print("  Press 1-5: Jump to that match")
        print("  Press N (or Right Arrow): Next match")
        print("  Press P (or Left Arrow): Previous match")
        print("  Press Q or ESC: Quit\n")
        
        current_idx = 0
        
        while True:
            match_info = top_matches[current_idx]
            
            print(f"\nShowing match #{current_idx + 1}/{len(top_matches)}: {match_info['name']}")
            
            # Load the match image
            match_img = cv2.imread(match_info['path'])
            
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
            
            cv2.imshow(f'Match #{current_idx + 1}: {match_info["name"]} ({match_info["score"]:.1f}%)', img_matches_resized)
            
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
