"""Data model for image match results."""

from dataclasses import dataclass
from typing import List, Optional, Any


@dataclass
class MatchResult:
    """Standardized result for image matching.
    
    Attributes:
        name: Filename of the matched image
        path: Full path to the matched image
        score: Match score normalized to 0-100 (100 = perfect match)
        details: Optional dictionary for matcher-specific metadata
    """
    name: str
    path: str
    score: float
    details: Optional[dict] = None
    
    def __post_init__(self):
        """Validate that score is in valid range."""
        if not 0 <= self.score <= 100:
            raise ValueError(f"Score must be between 0 and 100, got {self.score}")


@dataclass
class MatchOutput:
    """Complete output from a matching operation.
    
    Attributes:
        results: List of match results, sorted by score (best first)
        input_image: Path to the input image
        matcher_type: Type of matcher used ('sift' or 'phash')
        total_compared: Total number of images compared
        errors: List of error messages for failed comparisons
        metadata: Optional matcher-specific metadata
        max_results: Maximum number of results to return (default: 5)
    """
    results: List[MatchResult]
    input_image: str
    matcher_type: str
    total_compared: int
    errors: List[dict] = None
    metadata: Optional[dict] = None
    max_results: int = 5
    
    def __post_init__(self):
        """Initialize defaults and sort results."""
        if self.errors is None:
            self.errors = []
        if self.metadata is None:
            self.metadata = {}
        
        # Ensure results are sorted by score (descending)
        self.results.sort(key=lambda x: x.score, reverse=True)
    
    def get_top_results(self, n: Optional[int] = None) -> List[MatchResult]:
        """Get top N results.
        
        Args:
            n: Number of results to return. If None, uses max_results.
            
        Returns:
            List of top N match results
        """
        if n is None:
            n = self.max_results
        return self.results[:n]
    
    def has_errors(self) -> bool:
        """Check if any errors occurred during matching."""
        return len(self.errors) > 0
    
    def get_success_rate(self) -> float:
        """Calculate percentage of successful comparisons.
        
        Returns:
            Success rate as percentage (0-100)
        """
        if self.total_compared == 0:
            return 0.0
        successful = len(self.results)
        return (successful / self.total_compared) * 100
