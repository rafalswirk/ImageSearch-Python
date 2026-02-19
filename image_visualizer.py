"""Interactive image visualization for match results."""

import cv2
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional
from match_result import MatchOutput, MatchResult
from image_utils import imread_unicode


class ImageVisualizer(ABC):
    """Base class for interactive image match visualization."""
    
    def __init__(self, window_width: int = 800):
        """Initialize visualizer.
        
        Args:
            window_width: Target width for display window in pixels
        """
        self.window_width = window_width
        self.current_idx = 0
    
    def _resize_for_display(self, image: np.ndarray) -> np.ndarray:
        """Resize image to fit display window.
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        if width > self.window_width:
            aspect_ratio = height / width
            target_height = int(self.window_width * aspect_ratio)
            return cv2.resize(image, (self.window_width, target_height))
        return image
    
    def _handle_keypress(self, key: int, total_matches: int) -> Optional[int]:
        """Handle keyboard navigation.
        
        Args:
            key: Key code from cv2.waitKey()
            total_matches: Total number of matches available
            
        Returns:
            New index if navigation key pressed, None to quit, -1 to stay
        """
        # Q or ESC - quit
        if key == ord('q') or key == ord('Q') or key == 27:
            return None
        
        # N or Right Arrow - next
        elif key == ord('n') or key == ord('N') or key == 83:
            return (self.current_idx + 1) % total_matches
        
        # P or Left Arrow - previous
        elif key == ord('p') or key == ord('P') or key == 81:
            return (self.current_idx - 1) % total_matches
        
        # Numbers 1-9 - jump to specific match
        elif ord('1') <= key <= ord('9'):
            idx = key - ord('1')
            if idx < total_matches:
                return idx
        
        return -1  # No change
    
    def _print_controls(self):
        """Print navigation controls."""
        print("\n" + "=" * 70)
        print("INTERACTIVE VIEWER")
        print("=" * 70)
        print("\nControls:")
        print("  Press 1-9: Jump to that match")
        print("  Press N (or Right Arrow): Next match")
        print("  Press P (or Left Arrow): Previous match")
        print("  Press Q or ESC: Quit\n")
    
    @abstractmethod
    def create_visualization(self, input_image: np.ndarray, match_result: MatchResult, 
                           match_output: MatchOutput) -> Optional[np.ndarray]:
        """Create visualization image for a match result.
        
        Args:
            input_image: The original input image
            match_result: The match result to visualize
            match_output: Complete match output with metadata
            
        Returns:
            Visualization image or None if error
        """
        raise NotImplementedError
    
    def show_interactive(self, input_image_path: str, match_output: MatchOutput):
        """Show interactive viewer for match results.
        
        Args:
            input_image_path: Path to the input image
            match_output: Match output containing results
        """
        # Load input image
        input_img = imread_unicode(input_image_path)
        if input_img is None:
            print(f"Error: Could not load input image {input_image_path}")
            return
        
        results = match_output.get_top_results()
        if not results:
            print("No results to visualize")
            return
        
        self._print_controls()
        self.current_idx = 0
        
        while True:
            match_result = results[self.current_idx]
            
            print(f"\nShowing match #{self.current_idx + 1}/{len(results)}: {match_result.name}")
            
            # Create visualization
            vis_img = self.create_visualization(input_img, match_result, match_output)
            
            if vis_img is None:
                print(f"  ✗ Error creating visualization")
                break
            
            # Resize for display
            vis_img_resized = self._resize_for_display(vis_img)
            
            # Show window
            window_name = f'Match #{self.current_idx + 1}: {match_result.name} ({match_result.score:.1f}%)'
            cv2.imshow(window_name, vis_img_resized)
            
            # Wait for key press and handle navigation
            key = cv2.waitKey(0) & 0xFF
            new_idx = self._handle_keypress(key, len(results))
            
            if new_idx is None:  # Quit
                break
            elif new_idx >= 0:  # Navigate
                self.current_idx = new_idx
            
            cv2.destroyAllWindows()


class SiftVisualizer(ImageVisualizer):
    """Visualizer for SIFT feature matching results."""
    
    def __init__(self, matcher, window_width: int = 800, max_features: int = 50):
        """Initialize SIFT visualizer.
        
        Args:
            matcher: SiftMatcher instance
            window_width: Target width for display window
            max_features: Maximum number of feature matches to draw
        """
        super().__init__(window_width)
        self.matcher = matcher
        self.max_features = max_features
    
    def create_visualization(self, input_image: np.ndarray, match_result: MatchResult, 
                           match_output: MatchOutput) -> Optional[np.ndarray]:
        """Create SIFT feature matching visualization.
        
        Args:
            input_image: The original input image
            match_result: The match result to visualize
            match_output: Complete match output with metadata
            
        Returns:
            Visualization image showing feature matches
        """
        # Get input keypoints and descriptors from metadata
        keypoints_input = match_output.metadata.get('input_keypoints')
        descriptors_input = match_output.metadata.get('input_descriptors')
        
        if keypoints_input is None or descriptors_input is None:
            return None
        
        # Load match image
        match_img = imread_unicode(match_result.path)
        if match_img is None:
            return None
        
        # Resize match image
        match_img, _ = self.matcher.resize_image(match_img)
        
        # Extract features from match image
        kp_match, desc_match = self.matcher.extract_features(match_img)
        
        if kp_match is None or desc_match is None:
            return None
        
        # Match features
        matches = self.matcher.match_features(descriptors_input, desc_match)
        
        # Visualize matches
        vis_img = self.matcher.visualize_matches(
            input_image, keypoints_input,
            match_img, kp_match,
            matches, max_matches=self.max_features
        )
        
        return vis_img


class PhashVisualizer(ImageVisualizer):
    """Visualizer for perceptual hash matching results."""
    
    def __init__(self, window_width: int = 800):
        """Initialize phash visualizer.
        
        Args:
            window_width: Target width for display window
        """
        super().__init__(window_width)
    
    def _add_text_overlay(self, image: np.ndarray, match_result: MatchResult, 
                         title: str) -> np.ndarray:
        """Add text overlay to image.
        
        Args:
            image: Input image
            match_result: Match result with score info
            title: Title text (e.g., "Input" or "Match")
            
        Returns:
            Image with text overlay
        """
        img = image.copy()
        h, w = img.shape[:2]
        
        # Create semi-transparent overlay bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)
        
        # Add title
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, title, (10, 30), font, 0.8, (255, 255, 255), 2)
        
        # Add score/distance if it's a match image
        if title != "Input Image":
            distance = match_result.details.get('distance', 0)
            score_text = f"Score: {match_result.score:.1f}%  Distance: {distance}"
            cv2.putText(img, score_text, (10, 55), font, 0.6, (255, 255, 255), 1)
        
        return img
    
    def _resize_to_same_height(self, img1: np.ndarray, img2: np.ndarray) -> tuple:
        """Resize images to have the same height while maintaining aspect ratio.
        
        Args:
            img1: First image
            img2: Second image
            
        Returns:
            Tuple of (resized_img1, resized_img2)
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Use the smaller height
        target_height = min(h1, h2)
        
        # Resize both images to target height
        if h1 != target_height:
            aspect1 = w1 / h1
            new_w1 = int(target_height * aspect1)
            img1 = cv2.resize(img1, (new_w1, target_height))
        
        if h2 != target_height:
            aspect2 = w2 / h2
            new_w2 = int(target_height * aspect2)
            img2 = cv2.resize(img2, (new_w2, target_height))
        
        return img1, img2
    
    def create_visualization(self, input_image: np.ndarray, match_result: MatchResult, 
                           match_output: MatchOutput) -> Optional[np.ndarray]:
        """Create side-by-side comparison visualization.
        
        Args:
            input_image: The original input image
            match_result: The match result to visualize
            match_output: Complete match output with metadata
            
        Returns:
            Visualization image showing side-by-side comparison
        """
        # Load match image
        match_img = imread_unicode(match_result.path)
        if match_img is None:
            return None
        
        # Resize images to same height
        input_resized, match_resized = self._resize_to_same_height(input_image, match_img)
        
        # Add text overlays
        input_with_text = self._add_text_overlay(input_resized, match_result, "Input Image")
        match_with_text = self._add_text_overlay(match_resized, match_result, match_result.name)
        
        # Concatenate horizontally
        vis_img = np.hstack([input_with_text, match_with_text])
        
        # Add separator line
        h, w = vis_img.shape[:2]
        mid = input_with_text.shape[1]
        cv2.line(vis_img, (mid, 0), (mid, h), (0, 255, 0), 3)
        
        return vis_img


def create_visualizer(matcher_type: str, matcher=None, **kwargs) -> ImageVisualizer:
    """Factory function to create appropriate visualizer.
    
    Args:
        matcher_type: Type of matcher ('sift' or 'phash')
        matcher: Matcher instance (required for SIFT)
        **kwargs: Additional arguments passed to visualizer
        
    Returns:
        Appropriate visualizer instance
    """
    if matcher_type == 'sift':
        if matcher is None:
            raise ValueError("Matcher instance required for SIFT visualizer")
        return SiftVisualizer(matcher, **kwargs)
    elif matcher_type == 'phash':
        return PhashVisualizer(**kwargs)
    else:
        raise ValueError(f"Unknown matcher type: {matcher_type}")
