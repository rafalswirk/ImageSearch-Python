"""Example demonstrating the new data model and formatter."""

from match_result import MatchResult, MatchOutput
from output_formatter import OutputFormatter, CompactFormatter


def example_usage():
    """Demonstrate how to use the new standardized output format."""
    
    # Create some example match results
    results = [
        MatchResult(
            name="image1.jpg",
            path="data/image1.jpg",
            score=95.5,
            details={"distance": 3, "matches": 450}
        ),
        MatchResult(
            name="image2.jpg",
            path="data/image2.jpg",
            score=87.2,
            details={"distance": 8, "matches": 380}
        ),
        MatchResult(
            name="image3.jpg",
            path="data/image3.jpg",
            score=72.4,
            details={"distance": 15, "matches": 290}
        ),
        MatchResult(
            name="image4.jpg",
            path="data/image4.jpg",
            score=45.1,
            details={"distance": 25, "matches": 120}
        ),
    ]
    
    # Create match output with default max_results=5
    match_output = MatchOutput(
        results=results,
        input_image="1_ref.jpg",
        matcher_type="phash",
        total_compared=10,
        errors=[{"path": "data/corrupt.jpg", "error": "Cannot read file"}],
        metadata={
            "hash_size": 32,
            "threshold": 25,
            "cache_hits": 8
        },
        max_results=5  # Default, can be customized
    )
    
    # Example 1: Full formatter (default)
    print("=" * 70)
    print("EXAMPLE 1: FULL FORMATTER")
    print("=" * 70)
    formatter = OutputFormatter()
    formatter.print_results(match_output)
    
    print("\n\n")
    
    # Example 2: Full formatter with custom max_results
    print("=" * 70)
    print("EXAMPLE 2: SHOW ONLY TOP 2 RESULTS")
    print("=" * 70)
    formatter.print_results(match_output, max_results=2)
    
    print("\n\n")
    
    # Example 3: Compact formatter
    print("=" * 70)
    print("EXAMPLE 3: COMPACT FORMATTER")
    print("=" * 70)
    compact = CompactFormatter()
    compact.print_results(match_output)
    
    print("\n\n")
    
    # Example 4: Programmatic access to results
    print("=" * 70)
    print("EXAMPLE 4: PROGRAMMATIC ACCESS")
    print("=" * 70)
    print(f"Top 3 results:")
    for result in match_output.get_top_results(3):
        print(f"  - {result.name}: {result.score:.1f}%")
    
    print(f"\nSuccess rate: {match_output.get_success_rate():.1f}%")
    print(f"Has errors: {match_output.has_errors()}")


if __name__ == "__main__":
    example_usage()
