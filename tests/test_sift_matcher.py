"""Tests for SiftMatcher."""

import pytest
import re
from pathlib import Path


@pytest.mark.skipif(
    not Path(__file__).parent.joinpath("test_data", "reference_images").exists() or
    not Path(__file__).parent.joinpath("test_data", "test_images").exists(),
    reason="Test data directories not found"
)
def test_sift_matching(sift_matcher, reference_images, test_images):
    """Test that SIFT feature matching correctly identifies matching images."""
    # Skip if no images available
    if not reference_images or not test_images:
        pytest.skip("No reference or test images available")
    
    # Test each reference image
    for ref_image_path in reference_images:
        # Extract the number from the reference filename (e.g., "1" from "1_ref.jpg")
        ref_filename = Path(ref_image_path).stem  # e.g., "1_ref"
        match = re.match(r'^(\d+)_ref', ref_filename)
        
        if not match:
            pytest.skip(f"Reference image {ref_filename} doesn't match expected pattern")
            continue
        
        expected_number = match.group(1)  # e.g., "1"
        expected_filename = f"{expected_number}.jpg"
        
        # Extract features for reference image
        ref_kp, ref_desc, _ = sift_matcher.process_image(ref_image_path, use_cache=False)
        assert ref_kp is not None and ref_desc is not None, (
            f"Failed to extract features for {ref_image_path}"
        )
        assert len(ref_kp) > 0, f"No keypoints detected in {ref_image_path}"
        
        # Find best match among test images
        best_match_path = None
        best_score = 0.0
        best_match_count = 0
        
        for test_image_path in test_images:
            test_kp, test_desc, _ = sift_matcher.process_image(test_image_path, use_cache=False)
            
            if test_kp is None or test_desc is None or len(test_kp) == 0:
                continue
            
            # Match features
            matches = sift_matcher.match_features(ref_desc, test_desc)
            match_count = len(matches)
            
            # Calculate match score as percentage of reference keypoints matched
            score = sift_matcher.calculate_match_score(matches, len(ref_kp))
            
            if score > best_score:
                best_score = score
                best_match_path = test_image_path
                best_match_count = match_count
        
        # Verify we found a match
        assert best_match_path is not None, f"No valid test images found to match {ref_image_path}"
        
        # Extract filename from best match
        best_match_filename = Path(best_match_path).name
        
        # Verify the best match is the expected image
        assert best_match_filename == expected_filename, (
            f"Expected {ref_filename}.jpg to match {expected_filename}, "
            f"but best match was {best_match_filename} "
            f"(matches: {best_match_count}, score: {best_score:.1f}%)"
        )
        
        # Verify it's actually a good match (score should be reasonable)
        assert best_score > 10.0, (
            f"Best match {best_match_filename} for {ref_filename}.jpg has score {best_score:.1f}% "
            f"which is too low (expected > 10%)"
        )


@pytest.mark.skipif(
    not Path(__file__).parent.joinpath("test_data", "reference_images").exists() or
    not Path(__file__).parent.joinpath("test_data", "test_images").exists(),
    reason="Test data directories not found"
)
def test_sift_feature_extraction(sift_matcher, reference_images, test_images):
    """Test that SIFT feature extraction works for all images."""
    # Skip if no images available
    all_images = reference_images + test_images
    if not all_images:
        pytest.skip("No images available")
    
    for image_path in all_images:
        keypoints, descriptors, image = sift_matcher.process_image(image_path, use_cache=False)
        
        # Verify features were extracted
        assert keypoints is not None, f"Failed to extract keypoints from {Path(image_path).name}"
        assert descriptors is not None, f"Failed to extract descriptors from {Path(image_path).name}"
        
        # Verify we got some features
        assert len(keypoints) > 0, f"No keypoints detected in {Path(image_path).name}"
        assert len(descriptors) > 0, f"No descriptors extracted from {Path(image_path).name}"
        
        # Verify keypoints and descriptors match
        assert len(keypoints) == len(descriptors), (
            f"Keypoint count ({len(keypoints)}) doesn't match descriptor count ({len(descriptors)}) "
            f"for {Path(image_path).name}"
        )


@pytest.mark.skipif(
    not Path(__file__).parent.joinpath("test_data", "reference_images").exists() or
    not Path(__file__).parent.joinpath("test_data", "test_images").exists(),
    reason="Test data directories not found"
)
def test_sift_match_quality(sift_matcher, reference_images, test_images):
    """Test that match quality is high for corresponding images."""
    # Skip if no images available
    if not reference_images or not test_images:
        pytest.skip("No reference or test images available")
    
    for ref_image_path in reference_images:
        ref_kp, ref_desc, _ = sift_matcher.process_image(ref_image_path, use_cache=False)
        
        if ref_kp is None or ref_desc is None:
            continue
        
        # Find the corresponding test image
        ref_filename = Path(ref_image_path).stem
        match = re.match(r'^(\d+)_ref', ref_filename)
        
        if not match:
            continue
        
        expected_number = match.group(1)
        expected_path = None
        
        for test_image_path in test_images:
            if Path(test_image_path).stem == expected_number:
                expected_path = test_image_path
                break
        
        if expected_path:
            test_kp, test_desc, _ = sift_matcher.process_image(expected_path, use_cache=False)
            
            if test_kp is not None and test_desc is not None:
                matches = sift_matcher.match_features(ref_desc, test_desc)
                score = sift_matcher.calculate_match_score(matches, len(ref_kp))
                
                # Matching images should have reasonable match scores
                assert score > 15.0, (
                    f"Match score for {ref_filename} and {Path(expected_path).name} "
                    f"is only {score:.1f}%, expected > 15%"
                )
                
                # Should have a decent number of matches
                assert len(matches) > 10, (
                    f"Only {len(matches)} feature matches found between {ref_filename} "
                    f"and {Path(expected_path).name}, expected > 10"
                )
