"""Quick test of SIFT matcher with new data model."""

from sift_matcher import SiftMatcher
from output_formatter import OutputFormatter

# Test with just 2-3 images for speed
INPUT_IMAGE = '1_ref.jpg'
TEST_IMAGES = [
    'data/1.jpg',
    'data/2.jpg',
]

print("Testing SIFT matcher with new data model...")
print(f"Input: {INPUT_IMAGE}")
print(f"Testing against {len(TEST_IMAGES)} images\n")

matcher = SiftMatcher(
    nfeatures=500,
    contrast_threshold=0.09,
    edge_threshold=9,
    match_threshold_percent=20
)

match_output = matcher.match(INPUT_IMAGE, TEST_IMAGES)
match_output.max_results = 3

formatter = OutputFormatter()
formatter.print_results(match_output)

print("\n" + "=" * 70)
print("ACCESSING RESULTS PROGRAMMATICALLY")
print("=" * 70)
print(f"Matcher type: {match_output.matcher_type}")
print(f"Metadata keys: {list(match_output.metadata.keys())}")
print(f"Number of results: {len(match_output.results)}")

if match_output.results:
    best = match_output.results[0]
    print(f"\nBest match:")
    print(f"  Name: {best.name}")
    print(f"  Score: {best.score:.1f}%")
    print(f"  Details: {best.details}")
