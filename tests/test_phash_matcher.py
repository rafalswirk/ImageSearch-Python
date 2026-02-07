"""Tests for PerceptualHashMatcher."""

import pytest
import re
from pathlib import Path


@pytest.mark.skipif(
    not Path(__file__).parent.joinpath("test_data", "reference_images").exists() or
    not Path(__file__).parent.joinpath("test_data", "test_images").exists(),
    reason="Test data directories not found"
)
def test_phash_matching(phash_matcher, reference_images, test_images):
    """Test that perceptual hash matching correctly identifies matching images."""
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
        
        # Compute hash for reference image
        ref_hash = phash_matcher.process_image(ref_image_path, use_cache=False)
        assert ref_hash is not None, f"Failed to compute hash for {ref_image_path}"
        
        # Find best match among test images
        best_match_path = None
        best_distance = float('inf')
        
        for test_image_path in test_images:
            test_hash = phash_matcher.process_image(test_image_path, use_cache=False)
            
            if test_hash is None:
                continue
            
            distance = phash_matcher.compare_hashes(ref_hash, test_hash)
            
            if distance < best_distance:
                best_distance = distance
                best_match_path = test_image_path
        
        # Verify we found a match
        assert best_match_path is not None, f"No valid test images found to match {ref_image_path}"
        
        # Extract filename from best match
        best_match_filename = Path(best_match_path).name
        
        # Verify the best match is the expected image
        match_score = phash_matcher.calculate_match_score(best_distance)
        assert best_match_filename == expected_filename, (
            f"Expected {ref_filename}.jpg to match {expected_filename}, "
            f"but best match was {best_match_filename} "
            f"(distance: {best_distance}, score: {match_score:.1f}%)"
        )


@pytest.mark.skipif(
    not Path(__file__).parent.joinpath("test_data", "reference_images").exists() or
    not Path(__file__).parent.joinpath("test_data", "test_images").exists(),
    reason="Test data directories not found"
)
def test_phash_match_scores(phash_matcher, reference_images, test_images):
    """Test that match scores are reasonable for matching images."""
    # Skip if no images available
    if not reference_images or not test_images:
        pytest.skip("No reference or test images available")
    
    for ref_image_path in reference_images:
        ref_hash = phash_matcher.process_image(ref_image_path, use_cache=False)
        
        if ref_hash is None:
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
            test_hash = phash_matcher.process_image(expected_path, use_cache=False)
            
            if test_hash is not None:
                distance = phash_matcher.compare_hashes(ref_hash, test_hash)
                score = phash_matcher.calculate_match_score(distance)
                
                # Matching images should have high match scores (>60%)
                assert score >60.0, (
                    f"Match score for {ref_filename} and {Path(expected_path).name} "
                    f"is only {score:.1f}%, expected > 60%"
                )
