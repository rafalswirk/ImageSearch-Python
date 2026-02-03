import cv2
import os
import glob
import numpy as np
import json

# Load input image
input_img = cv2.imread('IMG_20260203_202104015_MFNR.jpg')

# Check if input image was loaded successfully
if input_img is None:
    print("Error: Could not load input_image.jpg")
else:
    # Create SIFT detector optimized for DSLR images
    # DSLR images have high resolution and quality, so we can extract more features
    sift = cv2.SIFT_create(
        nfeatures=500,              # Unlimited features (DSLR images have lots of detail)
        nOctaveLayers=3,          # Standard pyramid layers for good scale invariance
        contrastThreshold=0.06,   # Lower than default to capture more features (DSLR has good contrast)
        edgeThreshold=12,         # Higher to include more edge features (DSLR has sharp edges)
        sigma=1.6                 # Standard Gaussian sigma
    )
    
    # Detect keypoints and compute descriptors for input image
    keypoints_input, descriptors_input = sift.detectAndCompute(input_img, None)
    
    print(f"Input image keypoints: {len(keypoints_input)}")
    print(f"\nComparing input_image.jpg with all images in 'data' directory...")
    print("=" * 70)
    
    # Get all image files from data directory
    data_dir = 'data'
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(data_dir, ext)))
        image_files.extend(glob.glob(os.path.join(data_dir, ext.upper())))
    
    # Remove duplicates (Windows is case-insensitive)
    image_files = list(set(image_files))
    image_files.sort()  # Sort for consistent order
    
    if not image_files:
        print(f"No images found in '{data_dir}' directory")
    else:
        # Match threshold as percentage (85% of input image keypoints)
        MATCH_THRESHOLD_PERCENT = 20
        match_threshold = int((MATCH_THRESHOLD_PERCENT / 100.0) * len(keypoints_input))
        
        print(f"Match threshold: {MATCH_THRESHOLD_PERCENT}% ({match_threshold} matches out of {len(keypoints_input)} input keypoints)\n")
        print(f"Found {len(image_files)} image(s) to compare\n")
        
        # Create BFMatcher
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        
        # Store results
        results = []
        total_images = len(image_files)
        best_match_info = None  # Store only path and metadata
        
        # Compare with each image in data directory
        for idx, img_path in enumerate(image_files, 1):
            img_name = os.path.basename(img_path)
            
            # Show progress
            print(f"\n[{idx}/{total_images}] Processing: {img_name}...")
            
            try:
                # Generate feature file path (same name as image but with .json extension)
                feature_file = os.path.splitext(img_path)[0] + '.json'
                descriptor_file = os.path.splitext(img_path)[0] + '_desc.npy'
                
                # Check if cached features exist
                if os.path.exists(feature_file) and os.path.exists(descriptor_file):
                    print(f"  Loading cached features from {os.path.basename(feature_file)}...")
                    
                    # Load keypoints from JSON
                    with open(feature_file, 'r') as f:
                        feature_data = json.load(f)
                    
                    # Reconstruct keypoints
                    keypoints_data = []
                    for kp_data in feature_data['keypoints']:
                        kp = cv2.KeyPoint(
                            x=kp_data['pt'][0],
                            y=kp_data['pt'][1],
                            size=kp_data['size'],
                            angle=kp_data['angle'],
                            response=kp_data['response'],
                            octave=kp_data['octave']
                        )
                        keypoints_data.append(kp)
                    
                    # Load descriptors
                    descriptors_data = np.load(descriptor_file)
                    
                    print(f"  Loaded {len(keypoints_data)} cached keypoints")
                else:
                    print(f"  No cached features found, analyzing image...")
                    
                    data_img = cv2.imread(img_path)
                    
                    if data_img is None:
                        print(f"  ✗ Error loading image")
                        continue
                    
                    # Resize large images to speed up processing (max 1200px on longest side)
                    max_dimension = 1200
                    height, width = data_img.shape[:2]
                    if max(height, width) > max_dimension:
                        scale = max_dimension / max(height, width)
                        new_width = int(width * scale)
                        new_height = int(height * scale)
                        data_img = cv2.resize(data_img, (new_width, new_height))
                        print(f"  Resized from {width}x{height} to {new_width}x{new_height}")
                    
                    # Detect keypoints and descriptors
                    print(f"  Detecting features...")
                    keypoints_data, descriptors_data = sift.detectAndCompute(data_img, None)
                    
                    # Save features to cache
                    if descriptors_data is not None and len(keypoints_data) > 0:
                        feature_cache = {
                            'image': img_name,
                            'keypoint_count': len(keypoints_data),
                            'keypoints': [
                                {
                                    'pt': [kp.pt[0], kp.pt[1]],
                                    'size': kp.size,
                                    'angle': kp.angle,
                                    'response': kp.response,
                                    'octave': kp.octave
                                } for kp in keypoints_data
                            ]
                        }
                        
                        with open(feature_file, 'w') as f:
                            json.dump(feature_cache, f, indent=2)
                        
                        np.save(descriptor_file, descriptors_data)
                        
                        print(f"  Saved features to {os.path.basename(feature_file)}")
                
                # Match descriptors
                if descriptors_data is not None and len(keypoints_data) > 0:
                    print(f"  Matching {len(keypoints_data)} keypoints...")
                    matches = bf.match(descriptors_input, descriptors_data)
                    matches = sorted(matches, key=lambda x: x.distance)
                    
                    # Calculate match percentage
                    match_percent = (len(matches) / len(keypoints_input)) * 100
                    
                    # Store result (without the full image to save memory)
                    result = {
                        'name': img_name,
                        'path': img_path,
                        'matches': len(matches),
                        'match_percent': match_percent,
                        'keypoints': len(keypoints_data)
                    }
                    results.append(result)
                    
                    # Keep track of best match - only store path, not the image
                    if best_match_info is None or len(matches) > best_match_info['matches']:
                        best_match_info = {
                            'name': img_name,
                            'path': img_path,
                            'matches': len(matches),
                            'match_percent': match_percent
                        }
                    
                    # Print result
                    match_status = "✓ MATCHED" if len(matches) >= match_threshold else "✗ NO MATCH"
                    print(f"  Status: {match_status}")
                    print(f"  Matches: {len(matches)} ({match_percent:.1f}%)")
                    print(f"  Threshold: {match_threshold} ({MATCH_THRESHOLD_PERCENT}%)")
                    print(f"  Keypoints: {len(keypoints_data)}")
                else:
                    print(f"  ✗ No keypoints detected")
                    
            except Exception as e:
                print(f"  ✗ Error processing image: {str(e)}")
                continue
        
        print("\n" + "=" * 70)
        print("SUMMARY - TOP 5 BEST MATCHES")
        print("=" * 70)
        
        # Sort results by number of matches
        results.sort(key=lambda x: x['matches'], reverse=True)
        
        if results:
            # Show top 5 matches
            top_5 = results[:5]
            
            print(f"\nTop {len(top_5)} match(es):\n")
            for i, match in enumerate(top_5, 1):
                match_status = "✓" if match['matches'] >= match_threshold else "✗"
                print(f"{i}. {match_status} {match['name']}")
                print(f"   Path: {match['path']}")
                print(f"   Matches: {match['matches']} ({match['match_percent']:.1f}%)")
                print()
            
            # Interactive viewer for top matches
            print("\nControls:")
            print("  Press 1-5: Jump to that match")
            print("  Press N (or Right Arrow): Next match")
            print("  Press P (or Left Arrow): Previous match")
            print("  Press Q or ESC: Quit\n")
            
            current_idx = 0
            
            while True:
                match_info = top_5[current_idx]
                
                print(f"\nShowing match #{current_idx + 1}/{len(top_5)}: {match_info['name']}")
                
                # Load the match image for visualization
                match_img = cv2.imread(match_info['path'])
                
                if match_img is not None:
                    # Resize for display if needed
                    max_dimension = 1200
                    height, width = match_img.shape[:2]
                    if max(height, width) > max_dimension:
                        scale = max_dimension / max(height, width)
                        new_width = int(width * scale)
                        new_height = int(height * scale)
                        match_img = cv2.resize(match_img, (new_width, new_height))
                    
                    if match_info['matches'] >= match_threshold:
                        # Detect keypoints again for visualization
                        keypoints_match, descriptors_match = sift.detectAndCompute(match_img, None)
                        matches_vis = bf.match(descriptors_input, descriptors_match)
                        matches_vis = sorted(matches_vis, key=lambda x: x.distance)
                        
                        # Visualize match
                        img_matches = cv2.drawMatches(input_img, keypoints_input, 
                                                    match_img, keypoints_match, 
                                                    matches_vis[:50], None, 
                                                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                    
                        # Resize to 800px width
                        target_width = 800
                        height, width = img_matches.shape[:2]
                        aspect_ratio = height / width
                        target_height = int(target_width * aspect_ratio)
                        
                        img_matches_resized = cv2.resize(img_matches, (target_width, target_height))
                        
                        # Display the result
                        cv2.imshow(f'Match #{current_idx + 1}: {match_info["name"]} ({match_info["match_percent"]:.1f}%)', img_matches_resized)
                    else:
                        # Show the matched image even if below threshold
                        target_width = 800
                        height, width = match_img.shape[:2]
                        aspect_ratio = height / width
                        target_height = int(target_width * aspect_ratio)
                        match_img_resized = cv2.resize(match_img, (target_width, target_height))
                        
                        cv2.imshow(f'Match #{current_idx + 1} (Below Threshold): {match_info["name"]}', match_img_resized)
                    
                    # Wait for key press
                    key = cv2.waitKey(0) & 0xFF
                    
                    # Handle navigation
                    if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                        break
                    elif key == ord('n') or key == ord('N') or key == 83:  # N or Right Arrow
                        current_idx = (current_idx + 1) % len(top_5)
                    elif key == ord('p') or key == ord('P') or key == 81:  # P or Left Arrow
                        current_idx = (current_idx - 1) % len(top_5)
                    elif key >= ord('1') and key <= ord('5'):  # Numbers 1-5
                        idx = key - ord('1')
                        if idx < len(top_5):
                            current_idx = idx
                    
                    cv2.destroyAllWindows()
                else:
                    print(f"  ✗ Error loading image for visualization")
                    break
        else:
            print("\nNo valid comparisons were made")