import cv2
import os
import glob
from sift_matcher import SiftMatcher
from phash_matcher import PerceptualHashMatcher

# Configuration
INPUT_IMAGE = 'IMG_20260203_202151082_MFNR.jpg'
DATA_DIR = 'data'
MATCHER_TYPE = 'sift'  # 'sift' or 'phash'
THRESHOLD_PERCENT = 20
TOP_K = 5

# Load input image
input_img = cv2.imread(INPUT_IMAGE)

# Check if input image was loaded successfully
if input_img is None:
    print(f"Error: Could not load {INPUT_IMAGE}")
else:
    print(f"Using {MATCHER_TYPE.upper()} matcher")
    print(f"Input image: {INPUT_IMAGE}")
    print("=" * 70)
    
    # Get all image files from data directory
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(DATA_DIR, ext)))
        image_files.extend(glob.glob(os.path.join(DATA_DIR, ext.upper())))
    
    # Remove duplicates (Windows is case-insensitive)
    image_files = list(set(image_files))
    image_files.sort()
    
    if not image_files:
        print(f"No images found in '{DATA_DIR}' directory")
    else:
        print(f"Found {len(image_files)} image(s) to compare\n")
        
        # Initialize matcher
        if MATCHER_TYPE == 'sift':
            matcher = SiftMatcher(nfeatures=500, contrast_threshold=0.09, edge_threshold=9)
            
            # Process input image
            keypoints_input, descriptors_input, _ = matcher.process_image(INPUT_IMAGE, use_cache=False)
            
            if descriptors_input is None:
                print("Error: Could not extract features from input image")
            else:
                print(f"Input image keypoints: {len(keypoints_input)}")
                match_threshold = int((THRESHOLD_PERCENT / 100.0) * len(keypoints_input))
                print(f"Match threshold: {THRESHOLD_PERCENT}% ({match_threshold} matches)\n")
                
                results = []
                
                # Compare with each image
                for idx, img_path in enumerate(image_files, 1):
                    img_name = os.path.basename(img_path)
                    print(f"[{idx}/{len(image_files)}] Processing: {img_name}...")
                    
                    try:
                        kp_data, desc_data, _ = matcher.process_image(img_path, use_cache=True)
                        
                        if desc_data is not None:
                            matches = matcher.match_features(descriptors_input, desc_data)
                            score = matcher.calculate_match_score(matches, len(keypoints_input))
                            
                            results.append({
                                'name': img_name,
                                'path': img_path,
                                'matches': len(matches),
                                'score': score,
                                'keypoints': len(kp_data)
                            })
                            
                            status = "✓ MATCHED" if len(matches) >= match_threshold else "✗ NO MATCH"
                            print(f"  Status: {status}")
                            print(f"  Matches: {len(matches)} ({score:.1f}%)")
                            print(f"  Keypoints: {len(kp_data)}\n")
                    except Exception as e:
                        print(f"  ✗ Error: {e}\n")
                
                # Sort by matches
                results.sort(key=lambda x: x['matches'], reverse=True)
                
        else:  # phash
            matcher = PerceptualHashMatcher(hash_size=16, threshold=15)
            
            # Process input image
            input_hash = matcher.process_image(INPUT_IMAGE, use_cache=True)
            
            if input_hash is None:
                print("Error: Could not compute hash for input image")
            else:
                print(f"Input image hash computed\n")
                
                results = []
                
                # Compare with each image
                for idx, img_path in enumerate(image_files, 1):
                    img_name = os.path.basename(img_path)
                    print(f"[{idx}/{len(image_files)}] Processing: {img_name}...")
                    
                    try:
                        img_hash = matcher.process_image(img_path, use_cache=True)
                        
                        if img_hash is not None:
                            distance = matcher.compare_hashes(input_hash, img_hash)
                            score = matcher.calculate_match_score(distance)
                            
                            results.append({
                                'name': img_name,
                                'path': img_path,
                                'distance': distance,
                                'score': score
                            })
                            
                            status = "✓ MATCHED" if matcher.is_match(distance) else "✗ NO MATCH"
                            print(f"  Status: {status}")
                            print(f"  Distance: {distance}")
                            print(f"  Score: {score:.1f}%\n")
                    except Exception as e:
                        print(f"  ✗ Error: {e}\n")
                
                # Sort by score
                results.sort(key=lambda x: x['score'], reverse=True)
        
        # Display results
        if results:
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
                    
                    if match_img is not None:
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
                    else:
                        print(f"  ✗ Error loading image for visualization")
                        break
        else:
            print("\nNo valid comparisons were made")