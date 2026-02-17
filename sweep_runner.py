#!/usr/bin/env python
"""
CLI tool to run parameter sweep for image matchers.

Usage:
    python sweep_runner.py --ground-truth ground_truth.json --matcher phash
    python sweep_runner.py --ground-truth ground_truth.json --matcher sift
    python sweep_runner.py --ground-truth ground_truth.json --matcher both
    python sweep_runner.py --ground-truth ground_truth.json --matcher phash --hash-sizes 8 12 16 --thresholds 10 15 20
"""

import argparse
import sys
from pathlib import Path

# Fix Unicode encoding on Windows and enable unbuffered output
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

from parameter_sweep import ParameterSweep
from ground_truth_utils import GroundTruthValidator
from sweep_reporter import SweepReporter
from cache_manager import CacheManager
import json


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run parameter sweep for image matching algorithms',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--ground-truth',
        type=str,
        required=True,
        help='Path to ground truth JSON file'
    )
    
    parser.add_argument(
        '--matcher',
        type=str,
        choices=['phash', 'sift', 'both'],
        default='both',
        help='Which matcher(s) to test'
    )
    
    # PHash parameters
    parser.add_argument(
        '--hash-sizes',
        type=int,
        nargs='+',
        default=[8, 12, 16, 20],
        help='Hash sizes to test for PHash'
    )
    
    parser.add_argument(
        '--thresholds',
        type=int,
        nargs='+',
        default=[5, 10, 15, 20, 25],
        help='Thresholds to test for PHash'
    )
    
    # SIFT parameters
    parser.add_argument(
        '--nfeatures',
        type=int,
        nargs='+',
        default=[300, 500, 1000],
        help='nfeatures values to test for SIFT'
    )
    
    parser.add_argument(
        '--contrast-thresholds',
        type=float,
        nargs='+',
        default=[0.05, 0.09, 0.15],
        help='Contrast thresholds to test for SIFT'
    )
    
    parser.add_argument(
        '--edge-thresholds',
        type=int,
        nargs='+',
        default=[9, 15],
        help='Edge thresholds to test for SIFT'
    )
    
    parser.add_argument(
        '--match-threshold-percents',
        type=int,
        nargs='+',
        default=[15, 20, 30],
        help='Match threshold percentages to test for SIFT'
    )
    
    # Output options
    parser.add_argument(
        '--output-dir',
        type=str,
        default='sweep_results',
        help='Directory for output reports'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        choices=['csv', 'json', 'html', 'all'],
        default='all',
        help='Output report format'
    )
    
    parser.add_argument(
        '--no-cache',
        action='store_true',
        help='Disable caching of extracted features'
    )
    
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Only validate ground truth file, do not run sweep'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        default=1,
        help='Evaluate metrics on top-k results only (default: 1 for exact match at rank #1)'
    )
    
    parser.add_argument(
        '--top-k-queries',
        type=int,
        default=None,
        help='Limit number of test queries from ground truth (None = use all queries, useful for quick testing)'
    )
    
    # Cache management options
    parser.add_argument(
        '--generate-cache',
        type=str,
        choices=['phash', 'sift', 'both'],
        default=None,
        help='Generate cache files for library images (phash/sift/both) before running sweep'
    )
    
    parser.add_argument(
        '--remove-cache',
        type=str,
        choices=['phash', 'sift', 'both'],
        default=None,
        help='Remove cache files from library (phash/sift/both) after completing sweep'
    )
    
    parser.add_argument(
        '--cache-stats',
        action='store_true',
        help='Show cache statistics for library directory and exit'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Load ground truth to get library path
    try:
        with open(args.ground_truth, 'r') as f:
            gt = json.load(f)
        if not gt['test_cases']:
            print("❌ No test cases in ground truth file")
            return 1
        search_library = gt['test_cases'][0]['search_library']
    except Exception as e:
        print(f"❌ Error reading ground truth: {e}")
        return 1
    
    # Handle --cache-stats
    if args.cache_stats:
        print(f"📊 Cache Statistics for: {search_library}\n")
        try:
            stats = CacheManager.get_cache_stats(search_library)
            print(f"   Total images: {stats['total_images']}")
            print(f"   PHash cache files: {stats['phash_cache_files']}")
            print(f"   SIFT keypoint cache files: {stats['sift_keypoint_cache_files']}")
            print(f"   SIFT descriptor cache files: {stats['sift_desc_cache_files']}")
            print(f"   Cache coverage: {stats['cache_coverage_percent']:.1f}%")
        except Exception as e:
            print(f"❌ Error getting cache stats: {e}")
            return 1
        return 0
    
    # Validate ground truth file
    try:
        print(f"Validating ground truth file: {args.ground_truth}")
        GroundTruthValidator.validate_file(args.ground_truth)
    except Exception as e:
        print(f"❌ Error validating ground truth: {e}")
        return 1
    
    if args.validate_only:
        print("✓ Ground truth file is valid!")
        return 0
    
    # Generate cache if requested
    if args.generate_cache:
        try:
            if args.generate_cache in ['phash', 'both']:
                CacheManager.generate_phash_cache(search_library, hash_size=args.hash_sizes[0])
            if args.generate_cache in ['sift', 'both']:
                CacheManager.generate_sift_cache(search_library, nfeatures=args.nfeatures[0],
                                                 contrast_threshold=args.contrast_thresholds[0],
                                                 edge_threshold=args.edge_thresholds[0])
        except Exception as e:
            print(f"❌ Error generating cache: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    # Initialize parameter sweep
    try:
        print(f"\n📊 Initializing parameter sweep...")
        sweep = ParameterSweep(args.ground_truth, top_k=args.top_k, top_k_queries=args.top_k_queries)
        if args.top_k_queries:
            print(f"   (Limited to top {args.top_k_queries} queries per test case)")
    except Exception as e:
        print(f"❌ Error initializing sweep: {e}")
        return 1
    
    # Run sweeps
    try:
        if args.matcher in ['phash', 'both']:
            sweep.sweep_phash(
                hash_sizes=args.hash_sizes,
                thresholds=args.thresholds,
                use_cache=not args.no_cache
            )
        
        if args.matcher in ['sift', 'both']:
            sweep.sweep_sift(
                nfeatures=args.nfeatures,
                contrast_thresholds=args.contrast_thresholds,
                edge_thresholds=args.edge_thresholds,
                match_threshold_percents=args.match_threshold_percents,
                use_cache=not args.no_cache
            )
    except Exception as e:
        print(f"❌ Error during sweep: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Generate reports
    try:
        reporter = SweepReporter(sweep.results, output_dir=args.output_dir)
        
        if args.format in ['csv', 'all']:
            reporter.to_csv()
        if args.format in ['json', 'all']:
            reporter.to_json()
        if args.format in ['html', 'all']:
            reporter.to_html()
        
        # Print summary
        reporter.print_summary()
        
        print(f"\n✓ Sweep completed!")
        print(f"  Reports saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ Error generating reports: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Remove cache if requested
    if args.remove_cache:
        try:
            CacheManager.remove_cache(search_library, matcher_type=args.remove_cache)
        except Exception as e:
            print(f"❌ Error removing cache: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
