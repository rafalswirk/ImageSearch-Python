import cv2

# Load two images
img1 = cv2.imread('demo.jpg')
img2 = cv2.imread('demo2.jpg')

# Check if images were loaded successfully
if img1 is None:
    print("Error: Could not load demo.jpg")
elif img2 is None:
    print("Error: Could not load demo2.jpg")
else:
    # Create SIFT detector
    sift = cv2.SIFT_create()
    
    # Detect keypoints and compute descriptors for both images
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)
    
    print(f"Keypoints in image 1: {len(keypoints1)}")
    print(f"Keypoints in image 2: {len(keypoints2)}")
    
    # Create BFMatcher (Brute Force Matcher)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    
    # Match descriptors
    matches = bf.match(descriptors1, descriptors2)
    
    # Sort matches by distance (best matches first)
    matches = sorted(matches, key=lambda x: x.distance)
    
    print(f"Number of matches found: {len(matches)}")
    
    # Determine if images match based on number of good matches
    # A match is considered good if there are enough matches (threshold)
    MATCH_THRESHOLD = 10
    
    if len(matches) >= MATCH_THRESHOLD:
        print("\n✓ IMAGES MATCHED!")
        print(f"Found {len(matches)} matching features (threshold: {MATCH_THRESHOLD})")
    else:
        print("\n✗ IMAGES DO NOT MATCH")
        print(f"Only {len(matches)} matches found (threshold: {MATCH_THRESHOLD})")
    
    # Draw top matches
    img_matches = cv2.drawMatches(img1, keypoints1, img2, keypoints2, 
                                  matches[:50], None, 
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    # Resize image to 800px width with proportional height
    target_width = 800
    height, width = img_matches.shape[:2]
    aspect_ratio = height / width
    target_height = int(target_width * aspect_ratio)
    
    img_matches_resized = cv2.resize(img_matches, (target_width, target_height))
    
    # Display the result
    cv2.imshow('Feature Matches', img_matches_resized)
    
    # Wait for a key press (0 means wait indefinitely)
    cv2.waitKey(0)
    
    # Close all windows
    cv2.destroyAllWindows()