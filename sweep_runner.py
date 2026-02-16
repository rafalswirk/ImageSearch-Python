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

from parameter_sweep import ParameterSweep
from ground_truth_utils import GroundTruthValidator
from sweep_reporter import SweepReporter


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
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    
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
    
    # Initialize parameter sweep
    try:
        print(f"\n📊 Initializing parameter sweep...")
        sweep = ParameterSweep(args.ground_truth, top_k=args.top_k)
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
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
