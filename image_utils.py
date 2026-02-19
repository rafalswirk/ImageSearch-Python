"""Utility functions for image operations."""

import cv2
import numpy as np
from typing import Optional


def imread_unicode(filepath: str) -> Optional[np.ndarray]:
    """Read image from path with Unicode characters support.
    
    OpenCV's imread doesn't handle Unicode paths on Windows properly.
    This function reads the file as binary and decodes it.
    
    Args:
        filepath: Path to image file (can contain Unicode characters)
        
    Returns:
        Image as numpy array or None if reading fails
    """
    try:
        # Read file as binary stream
        with open(filepath, 'rb') as f:
            file_bytes = np.frombuffer(f.read(), dtype=np.uint8)
        # Decode image from binary data
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None
