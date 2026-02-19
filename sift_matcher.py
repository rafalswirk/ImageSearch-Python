import cv2
import os
import numpy as np
import json
from matcher_interface import ImageMatcher
from match_result import MatchResult, MatchOutput
from image_utils import imread_unicode


class SiftMatcher(ImageMatcher):
    """Image matcher using SIFT feature detection and matching."""
    
    def __init__(self, nfeatures: int, contrast_threshold: float, edge_threshold: int, match_threshold_percent: int):
        """
        Initialize SIFT matcher.
        
        Args:
            nfeatures: Maximum number of features to detect (0 = unlimited)
            contrast_threshold: Filter weak features (lower = more features)
            edge_threshold: Filter edge-like features (higher = more features)
            match_threshold_percent: Match threshold percentage
        """
        self.sift = cv2.SIFT_create(
            nfeatures=nfeatures,
            nOctaveLayers=3,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=1.6
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        self.max_dimension = 1200
        self.match_threshold_percent = match_threshold_percent
    
    def extract_features(self, image):
        """Extract SIFT features from an image."""
        return self.sift.detectAndCompute(image, None)
    
    def save_features(self, keypoints, descriptors, base_path):
        """Save features to cache files."""
        feature_file = base_path + '.json'
        descriptor_file = base_path + '_desc.npy'
        
        feature_cache = {
            'keypoint_count': len(keypoints),
            'keypoints': [
                {
                    'pt': [kp.pt[0], kp.pt[1]],
                    'size': kp.size,
                    'angle': kp.angle,
                    'response': kp.response,
                    'octave': kp.octave
                } for kp in keypoints
            ]
        }
        
        with open(feature_file, 'w') as f:
            json.dump(feature_cache, f, indent=2)
        
        np.save(descriptor_file, descriptors)
        return feature_file, descriptor_file
    
    def load_features(self, base_path):
        """Load features from cache files."""
        feature_file = base_path + '.json'
        descriptor_file = base_path + '_desc.npy'
        
        if not (os.path.exists(feature_file) and os.path.exists(descriptor_file)):
            return None, None
        
        try:
            with open(feature_file, 'r') as f:
                feature_data = json.load(f)
            
            keypoints = []
            for kp_data in feature_data['keypoints']:
                kp = cv2.KeyPoint(
                    x=kp_data['pt'][0],
                    y=kp_data['pt'][1],
                    size=kp_data['size'],
                    angle=kp_data['angle'],
                    response=kp_data['response'],
                    octave=kp_data['octave']
                )
                keypoints.append(kp)
            
            descriptors = np.load(descriptor_file)
            return keypoints, descriptors
        except Exception:
            return None, None
    
    def resize_image(self, image):
        """Resize large images for faster processing."""
        height, width = image.shape[:2]
        if max(height, width) > self.max_dimension:
            scale = self.max_dimension / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            return cv2.resize(image, (new_width, new_height)), True
        return image, False
    
    def match_features(self, descriptors1, descriptors2):
        """Match features between two descriptor sets."""
        if descriptors1 is None or descriptors2 is None:
            return []
        matches = self.matcher.match(descriptors1, descriptors2)
        return sorted(matches, key=lambda x: x.distance)
    
    def calculate_match_score(self, matches, total_keypoints):
        """Calculate match score as percentage."""
        if total_keypoints == 0:
            return 0.0
        return (len(matches) / total_keypoints) * 100
    
    def process_image(self, image_path, use_cache=True):
        """Process an image and return its features."""
        base_path = os.path.splitext(image_path)[0]
        
        # Try to load from cache
        if use_cache:
            keypoints, descriptors = self.load_features(base_path)
            if keypoints is not None:
                return keypoints, descriptors, None
        
        # Load and process image
        image = imread_unicode(image_path)
        if image is None:
            return None, None, None
        
        image, _ = self.resize_image(image)
        keypoints, descriptors = self.extract_features(image)
        
        # Save to cache
        if use_cache and descriptors is not None and len(keypoints) > 0:
            self.save_features(keypoints, descriptors, base_path)
        
        return keypoints, descriptors, image
    
    def visualize_matches(self, img1, kp1, img2, kp2, matches, max_matches=50):
        """Create visualization of feature matches."""
        return cv2.drawMatches(
            img1, kp1, img2, kp2, matches[:max_matches], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

    def match(self, image_to_match, image_paths, use_cache=True):
        keypoints_input, descriptors_input, _ = self.process_image(image_to_match, use_cache=False)

        if descriptors_input is None:
            return MatchOutput(
                results=[],
                input_image=image_to_match,
                matcher_type='sift',
                total_compared=len(image_paths),
                errors=[{'path': image_to_match, 'error': 'Could not extract features from input image'}],
                metadata={
                    'input_keypoints': None,
                    'input_descriptors': None,
                    'match_threshold': None
                }
            )

        match_threshold = int((self.match_threshold_percent / 100.0) * len(keypoints_input))
        results = []
        errors = []

        for img_path in image_paths:
            try:
                kp_data, desc_data, _ = self.process_image(img_path, use_cache=use_cache)

                if desc_data is not None:
                    matches = self.match_features(descriptors_input, desc_data)
                    score = self.calculate_match_score(matches, len(keypoints_input))

                    results.append(MatchResult(
                        name=os.path.basename(img_path),
                        path=img_path,
                        score=score,
                        details={
                            'matches': len(matches),
                            'keypoints': len(kp_data)
                        }
                    ))
            except Exception as e:
                errors.append({'path': img_path, 'error': str(e)})

        return MatchOutput(
            results=results,
            input_image=image_to_match,
            matcher_type='sift',
            total_compared=len(image_paths),
            errors=errors,
            metadata={
                'input_keypoints': keypoints_input,
                'input_descriptors': descriptors_input,
                'match_threshold': match_threshold,
                'match_threshold_percent': self.match_threshold_percent
            }
        )
