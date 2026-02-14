"""Test edge cases for the formatter."""

from match_result import MatchResult, MatchOutput
from output_formatter import OutputFormatter


# Create only 3 results
results = [
    MatchResult(name="image1.jpg", path="data/image1.jpg", score=95.5),
    MatchResult(name="image2.jpg", path="data/image2.jpg", score=87.2),
    MatchResult(name="image3.jpg", path="data/image3.jpg", score=72.4),
]

match_output = MatchOutput(
    results=results,
    input_image="test.jpg",
    matcher_type="phash",
    total_compared=3,
    max_results=5
)

formatter = OutputFormatter(show_errors=False, show_metadata=False)

print("Case 1: Ask for 10 results, but only 3 exist")
print("=" * 70)
top_10 = match_output.get_top_results(10)
print(f"Requested: 10 results")
print(f"Available: {len(results)} results")
print(f"Returned: {len(top_10)} results")
print()
formatter.print_results(match_output, max_results=10)

print("\n\n")
print("Case 2: Ask for 2 results when 3 exist")
print("=" * 70)
top_2 = match_output.get_top_results(2)
print(f"Requested: 2 results")
print(f"Available: {len(results)} results")
print(f"Returned: {len(top_2)} results")
print()
formatter.print_results(match_output, max_results=2)

print("\n\n")
print("Case 3: No max_results specified (uses default=5), but only 3 exist")
print("=" * 70)
formatter.print_results(match_output)  # Uses max_results=5 from MatchOutput

print("\n\n")
print("Case 4: Empty results with max_results=10")
print("=" * 70)
empty_output = MatchOutput(
    results=[],
    input_image="test.jpg",
    matcher_type="sift",
    total_compared=5,
    max_results=5
)
formatter.print_results(empty_output, max_results=10)
