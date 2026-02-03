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
        print("SUMMARY")
        print("=" * 70)
        
        # Sort results by number of matches
        results.sort(key=lambda x: x['matches'], reverse=True)
        
        if results and best_match_info:
            print(f"\nBest match: {best_match_info['name']}")
            print(f"Path: {best_match_info['path']}")
            print(f"Matches: {best_match_info['matches']} ({best_match_info['match_percent']:.1f}%)")
            
            # Load the best match image for visualization
            best_img = cv2.imread(best_match_info['path'])
            
            if best_img is not None:
                # Resize for display if needed
                max_dimension = 1200
                height, width = best_img.shape[:2]
                if max(height, width) > max_dimension:
                    scale = max_dimension / max(height, width)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    best_img = cv2.resize(best_img, (new_width, new_height))
                
                if best_match_info['matches'] >= match_threshold:
                    print("\n✓ MATCH FOUND - Showing feature matching visualization...")
                    
                    # Detect keypoints again for visualization
                    keypoints_best, descriptors_best = sift.detectAndCompute(best_img, None)
                    matches_best = bf.match(descriptors_input, descriptors_best)
                    matches_best = sorted(matches_best, key=lambda x: x.distance)
                    
                    # Visualize best match
                    img_matches = cv2.drawMatches(input_img, keypoints_input, 
                                                best_img, keypoints_best, 
                                                matches_best[:50], None, 
                                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                
                    # Resize to 800px width
                    target_width = 800
                    height, width = img_matches.shape[:2]
                    aspect_ratio = height / width
                    target_height = int(target_width * aspect_ratio)
                    
                    img_matches_resized = cv2.resize(img_matches, (target_width, target_height))
                    
                    # Display the result
                    cv2.imshow(f'Best Match: {best_match_info["name"]}', img_matches_resized)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                else:
                    print(f"\n✗ Best match score ({best_match_info['match_percent']:.1f}%) is below threshold ({MATCH_THRESHOLD_PERCENT}%)")
                    print("Showing best candidate anyway...")
                    
                    # Show the matched image even if below threshold
                    target_width = 800
                    height, width = best_img.shape[:2]
                    aspect_ratio = height / width
                    target_height = int(target_width * aspect_ratio)
                    best_img_resized = cv2.resize(best_img, (target_width, target_height))
                    
                    cv2.imshow(f'Best Match (Below Threshold): {best_match_info["name"]}', best_img_resized)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
        else:
            print("\nNo valid comparisons were made")