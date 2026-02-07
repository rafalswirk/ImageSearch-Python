"""Pytest configuration and fixtures for the image_search test suite."""

import pytest
import os
from pathlib import Path

# Add parent directory to path so tests can import the modules
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phash_matcher import PerceptualHashMatcher
from sift_matcher import SiftMatcher


@pytest.fixture(scope="session")
def test_data_dir():
    """Provide path to the test data directory."""
    return Path(__file__).parent / "test_data"


@pytest.fixture(scope="session")
def reference_images(test_data_dir):
    """
    Load reference images (query/input images).
    
    Returns a list of JPG image paths from test_data/reference_images/.
    These are the images you want to search for.
    """
    ref_dir = test_data_dir / "reference_images"
    images = list(ref_dir.glob("*.jpg")) + list(ref_dir.glob("*.JPG"))
    return [str(p) for p in images]


@pytest.fixture(scope="session")
def test_images(test_data_dir):
    """
    Load test images (database images to match against).
    
    Returns a list of JPG image paths from test_data/test_images/.
    These are the database images to search within.
    """
    test_dir = test_data_dir / "test_images"
    images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.JPG"))
    return [str(p) for p in images]


@pytest.fixture(scope="session")
def sample_images(reference_images, test_images):
    """
    Convenience fixture providing both reference and test images.
    
    Returns a dictionary with:
    - 'reference': List of reference image paths
    - 'test': List of test image paths
    """
    return {
        'reference': reference_images,
        'test': test_images
    }


@pytest.fixture
def phash_matcher():
    """Provide a PerceptualHashMatcher instance with settings from image_search.py."""
    return PerceptualHashMatcher(hash_size=32, threshold=25)


@pytest.fixture
def sift_matcher():
    """Provide a SiftMatcher instance with default settings."""
    return SiftMatcher(nfeatures=500, contrast_threshold=0.09, edge_threshold=9)
