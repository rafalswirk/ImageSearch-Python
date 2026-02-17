"""
Parameter sweep tool for evaluating matching algorithm configurations.

Tests different parameter combinations against a ground truth dataset
and generates metrics (precision, recall, F1 score) for each combination.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import time

from phash_matcher import PerceptualHashMatcher
from sift_matcher import SiftMatcher


@dataclass
class TestResult:
    """Results for a single parameter combination."""
    matcher_type: str
    parameters: Dict[str, Any]
    test_case_id: str
    query_image: str
    expected_matches: List[str]
    found_matches: List[Tuple[str, float]]  # (image_path, score)
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1_score: float
    execution_time: float
    top_k: Optional[int] = None  # If set, metrics evaluated on top-k results
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for reporting."""
        return {
            'matcher_type': self.matcher_type,
            'parameters': self.parameters,
            'test_case_id': self.test_case_id,
            'query_image': self.query_image,
            'expected_matches_count': len(self.expected_matches),
            'found_matches_count': len(self.found_matches),
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives,
            'precision': round(self.precision, 4),
            'recall': round(self.recall, 4),
            'f1_score': round(self.f1_score, 4),
            'execution_time': round(self.execution_time, 4),
            'top_k': self.top_k
        }


class ParameterSweep:
    """Main parameter sweep engine."""
    
    def __init__(self, ground_truth_file: str, library_base_path: str = '', top_k: Optional[int] = 1, top_k_queries: Optional[int] = None):
        """
        Initialize parameter sweep.
        
        Args:
            ground_truth_file: Path to ground truth JSON file
            library_base_path: Base path for library images (if relative paths in GT)
            top_k: Evaluate metrics on top-k results only (default: 1 for exact rank #1 match, None = all results)
            top_k_queries: Limit number of test queries from ground truth (None = use all)
        """
        self.ground_truth_file = ground_truth_file
        self.library_base_path = library_base_path
        self.top_k = top_k
        self.top_k_queries = top_k_queries
        self.ground_truth = self._load_ground_truth()
        self.results: List[TestResult] = []
        
    def _load_ground_truth(self) -> Dict[str, Any]:
        """Load and validate ground truth file."""
        with open(self.ground_truth_file, 'r') as f:
            gt = json.load(f)
        
        if 'ground_truth_version' not in gt:
            raise ValueError("ground_truth_version is required")
        
        if gt['ground_truth_version'] != 1:
            raise ValueError(f"Unsupported ground_truth_version: {gt['ground_truth_version']}")
        
        return gt
    
    def _resolve_path(self, path: str, base_dir: str = None) -> str:
        """Resolve relative paths."""
        if os.path.isabs(path):
            return path
        
        if base_dir:
            return os.path.join(base_dir, path)
        
        return path
    
    def _get_library_images(self, search_library: str) -> List[str]:
        """Get all images in library directory."""
        lib_path = self._resolve_path(search_library)
        
        if not os.path.isdir(lib_path):
            raise ValueError(f"Library directory not found: {lib_path}")
        
        images = []
        for file in os.listdir(lib_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.dng', '.nef', '.pef')):
                images.append(file)
        
        return sorted(images)
    
    def sweep_phash(self, 
                   hash_sizes: List[int] = None,
                   thresholds: List[int] = None,
                   use_cache: bool = True) -> List[TestResult]:
        """
        Sweep perceptual hash parameters.
        
        Args:
            hash_sizes: List of hash_size values to test
            thresholds: List of threshold values to test
            use_cache: Whether to use caching
            
        Returns:
            List of TestResult objects
        """
        if hash_sizes is None:
            hash_sizes = [8, 12, 16, 20]
        if thresholds is None:
            thresholds = [5, 10, 15, 20, 25]
        
        total_combos = len(hash_sizes) * len(thresholds)
        print(f"\n{'='*60}")
        print(f"PHash Sweep: {len(hash_sizes)} hash_sizes × {len(thresholds)} thresholds = {total_combos} combinations")
        print(f"{'='*60}")
        
        combo_num = 0
        for hash_size in hash_sizes:
            for threshold in thresholds:
                combo_num += 1
                params = {'hash_size': hash_size, 'threshold': threshold}
                print(f"\n[{combo_num}/{total_combos}] Testing: hash_size={hash_size}, threshold={threshold}")
                self._run_parameter_tests('phash', params, use_cache)
        
        return self.results
    
    def sweep_sift(self,
                  nfeatures: List[int] = None,
                  contrast_thresholds: List[float] = None,
                  edge_thresholds: List[int] = None,
                  match_threshold_percents: List[int] = None,
                  use_cache: bool = True) -> List[TestResult]:
        """
        Sweep SIFT parameters.
        
        Args:
            nfeatures: List of nfeatures values to test
            contrast_thresholds: List of contrast_threshold values to test
            edge_thresholds: List of edge_threshold values to test
            match_threshold_percents: List of match_threshold_percent values to test
            use_cache: Whether to use caching
            
        Returns:
            List of TestResult objects
        """
        if nfeatures is None:
            nfeatures = [300, 500, 1000]
        if contrast_thresholds is None:
            contrast_thresholds = [0.05, 0.09, 0.15]
        if edge_thresholds is None:
            edge_thresholds = [9, 15]
        if match_threshold_percents is None:
            match_threshold_percents = [15, 20, 30]
        
        total_combos = len(nfeatures) * len(contrast_thresholds) * len(edge_thresholds) * len(match_threshold_percents)
        
        print(f"\n{'='*60}")
        print(f"SIFT Sweep: {total_combos} parameter combinations")
        print(f"{'='*60}")
        
        for nf in nfeatures:
            for ct in contrast_thresholds:
                for et in edge_thresholds:
                    for mtp in match_threshold_percents:
                        params = {
                            'nfeatures': nf,
                            'contrast_threshold': ct,
                            'edge_threshold': et,
                            'match_threshold_percent': mtp
                        }
                        self._run_parameter_tests('sift', params, use_cache)
        
        return self.results
    
    def _run_parameter_tests(self, matcher_type: str, parameters: Dict[str, Any], use_cache: bool):
        """Run tests for a single parameter combination."""
        try:
            # Create matcher with parameters
            if matcher_type == 'phash':
                matcher = PerceptualHashMatcher(
                    hash_size=parameters['hash_size'],
                    threshold=parameters['threshold']
                )
            elif matcher_type == 'sift':
                matcher = SiftMatcher(
                    nfeatures=parameters['nfeatures'],
                    contrast_threshold=parameters['contrast_threshold'],
                    edge_threshold=parameters['edge_threshold'],
                    match_threshold_percent=parameters['match_threshold_percent']
                )
            else:
                raise ValueError(f"Unknown matcher type: {matcher_type}")
        except Exception as e:
            print(f"❌ Error creating matcher: {e}")
            import traceback
            traceback.print_exc()
            return
        
        # Test each test case
        for test_case in self.ground_truth['test_cases']:
            test_case_id = test_case['id']
            query_dir = self._resolve_path(test_case['query_images_dir'])
            search_library = self._resolve_path(test_case['search_library'])
            
            try:
                print(f"  Loading library images from {search_library}...")
                lib_images = self._get_library_images(search_library)
                print(f"  Found {len(lib_images)} library images")
            except Exception as e:
                print(f"❌ Error loading library images: {e}")
                continue
            
            # Limit number of queries if specified
            matches_to_process = test_case['matches']
            if self.top_k_queries is not None:
                matches_to_process = test_case['matches'][:self.top_k_queries]
            
            print(f"  Processing {len(matches_to_process)} queries...")
            query_num = 0
            
            for match_spec in matches_to_process:
                query_num += 1
                query_name = match_spec['query']
                expected_matches = set(match_spec['expected_matches'])
                
                query_path = os.path.join(query_dir, query_name)
                
                if not os.path.exists(query_path):
                    print(f"⚠️  Query not found: {query_path}")
                    continue
                
                try:
                    # Run matching
                    # For SIFT: disable all caching since parameters affect feature extraction
                    # For PHash: disable query caching, but library can use cache (threshold doesn't affect hash values)
                    use_lib_cache = (matcher_type == 'phash')
                    print(f"    [{query_num}/{len(matches_to_process)}] Matching {query_name}...", end='', flush=True)
                    start_time = time.time()
                    match_output = matcher.match(query_path, [os.path.join(search_library, img) for img in lib_images], use_cache=use_lib_cache)
                    elapsed = time.time() - start_time
                    print(f" {elapsed:.2f}s")
                    
                    # Extract matched image names
                    all_found_matches = [(os.path.basename(r.path), r.score) for r in match_output.results]
                    
                    # Filter to top-k if specified
                    if self.top_k is not None:
                        top_k_matches = all_found_matches[:self.top_k]
                        found_matches = {name: score for name, score in top_k_matches}
                    else:
                        found_matches = {name: score for name, score in all_found_matches}
                    
                    # Calculate metrics
                    tp, fp, fn, tn = self._calculate_metrics(expected_matches, found_matches, lib_images)
                    precision, recall, f1 = self._calculate_scores(tp, fp, fn)
                    
                    result = TestResult(
                        matcher_type=matcher_type,
                        parameters=parameters,
                        test_case_id=test_case_id,
                        query_image=query_name,
                        expected_matches=list(expected_matches),
                        found_matches=list(found_matches.items()),
                        true_positives=tp,
                        false_positives=fp,
                        false_negatives=fn,
                        true_negatives=tn,
                        precision=precision,
                        recall=recall,
                        f1_score=f1,
                        execution_time=elapsed,
                        top_k=self.top_k
                    )
                    
                    self.results.append(result)
                    
                    # Print progress
                    status = "✓" if f1 > 0.5 else "✗"
                    print(f"{status} [{test_case_id}] {query_name:<20} | Params: {self._format_params(parameters):<40} | F1: {f1:.3f}")
                    
                except Exception as e:
                    print(f"❌ Error processing query {query_name}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    
    def _calculate_metrics(self, expected: set, found: dict, all_library: list) -> Tuple[int, int, int, int]:
        """
        Calculate TP, FP, FN, TN.
        
        Args:
            expected: Set of expected matching image names
            found: Dict of found matches {image_name: score}
            all_library: List of all library image names
        """
        found_names = set(found.keys())
        expected_names = set(expected)
        all_names = set(all_library)
        
        true_positives = len(found_names & expected_names)
        false_positives = len(found_names - expected_names)
        false_negatives = len(expected_names - found_names)
        true_negatives = len(all_names - found_names - expected_names)
        
        return true_positives, false_positives, false_negatives, true_negatives
    
    def _calculate_scores(self, tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        """Calculate precision, recall, F1."""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1
    
    def _format_params(self, params: Dict[str, Any]) -> str:
        """Format parameters for display."""
        items = [f"{k}={v}" for k, v in sorted(params.items())]
        return ", ".join(items)
    
    def get_best_results(self, matcher_type: str = None, metric: str = 'f1_score', top_k: int = 5) -> List[TestResult]:
        """
        Get best parameter combinations.
        
        Args:
            matcher_type: Filter by matcher type (None = all)
            metric: Metric to sort by ('f1_score', 'precision', 'recall')
            top_k: Number of top results to return
            
        Returns:
            List of top TestResult objects
        """
        results = self.results
        
        if matcher_type:
            results = [r for r in results if r.matcher_type == matcher_type]
        
        # Sort by metric (descending)
        sorted_results = sorted(results, key=lambda r: getattr(r, metric), reverse=True)
        
        return sorted_results[:top_k]
    
    def summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        if not self.results:
            return {}
        
        by_matcher = {}
        for result in self.results:
            mt = result.matcher_type
            if mt not in by_matcher:
                by_matcher[mt] = []
            by_matcher[mt].append(result)
        
        summary = {}
        for matcher_type, results in by_matcher.items():
            f1_scores = [r.f1_score for r in results]
            summary[matcher_type] = {
                'total_tests': len(results),
                'avg_f1': round(sum(f1_scores) / len(f1_scores), 4),
                'best_f1': round(max(f1_scores), 4),
                'worst_f1': round(min(f1_scores), 4),
                'best_parameters': self.get_best_results(matcher_type, 'f1_score', 1)[0].parameters if results else None
            }
        
        return summary
