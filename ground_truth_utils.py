"""
Ground truth utilities for parameter sweep.

Provides helpers to create, validate, and manage ground truth files.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Set


class GroundTruthGenerator:
    """Generate ground truth files from data patterns."""
    
    @staticmethod
    def detect_pairs(data_dir: str, pair_pattern: str = ' (2)') -> Dict[str, List[str]]:
        """
        Auto-detect image pairs in directory using filename patterns.
        
        Args:
            data_dir: Directory to scan
            pair_pattern: Pattern indicating a paired image (e.g., ' (2)')
            
        Returns:
            Dict mapping base names to their pairs
            {
                '000001.jpg': ['000001 (2).jpg'],
                '000007.jpg': ['000007 (2).jpg']
            }
        """
        images = {}
        for file in os.listdir(data_dir):
            if not file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.dng', '.nef', '.pef')):
                continue
            
            # Remove extension
            name_without_ext = os.path.splitext(file)[0]
            
            # Check if this is a pair (contains pattern)
            if pair_pattern in name_without_ext:
                base_name = name_without_ext.replace(pair_pattern, '')
                if base_name not in images:
                    images[base_name] = []
                images[base_name].append(file)
            else:
                # This is a base image
                if name_without_ext not in images:
                    images[name_without_ext] = []
                # We'll associate pairs later
        
        return images
    
    @staticmethod
    def create_ground_truth(
        query_images: List[str],
        search_library_dir: str,
        matches_map: Dict[str, List[str]],
        output_file: str = 'ground_truth.json'
    ):
        """
        Create a ground truth JSON file.
        
        Args:
            query_images: List of query image filenames (or paths)
            search_library_dir: Path to search library directory
            matches_map: Dict mapping query names to list of matching image names
            output_file: Output file path
            
        Example:
            matches_map = {
                '1.jpg': ['000001 (2).jpg', '000001_variant.jpg'],
                '2.jpg': ['000007 (2).jpg']
            }
        """
        test_case = {
            'id': '01',
            'name': 'Basic test dataset',
            'query_images_dir': os.path.dirname(query_images[0]) if os.path.dirname(query_images[0]) else 'sample_data/queries',
            'search_library': search_library_dir,
            'matches': []
        }
        
        for query_image in query_images:
            query_name = os.path.basename(query_image)
            expected_matches = matches_map.get(query_name, [])
            
            if expected_matches:  # Only include if there are matches
                test_case['matches'].append({
                    'query': query_name,
                    'expected_matches': expected_matches
                })
        
        gt = {
            'ground_truth_version': 1,
            'test_cases': [test_case]
        }
        
        with open(output_file, 'w') as f:
            json.dump(gt, f, indent=2)
        
        print(f"✓ Ground truth created: {output_file}")
        print(f"  - Test cases: 1")
        print(f"  - Query images: {len(test_case['matches'])}")
        print(f"  - Total expected matches: {sum(len(m['expected_matches']) for m in test_case['matches'])}")
    
    @staticmethod
    def create_from_detected_pairs(
        data_dir: str,
        query_images: List[str],
        search_library_dir: str,
        output_file: str = 'ground_truth.json',
        pair_pattern: str = ' (2)'
    ):
        """
        Create ground truth by auto-detecting pairs in directory.
        
        Args:
            data_dir: Directory containing images to scan for pairs
            query_images: List of query image filenames
            search_library_dir: Path to search library directory
            output_file: Output file path
            pair_pattern: Pattern indicating paired images
        """
        # Detect pairs
        pairs = GroundTruthGenerator.detect_pairs(data_dir, pair_pattern)
        
        # Create matches map
        matches_map = {}
        for query in query_images:
            query_base = os.path.splitext(query)[0]
            if query_base in pairs:
                matches_map[query] = pairs[query_base][1:]  # All except first (which is likely the query itself)
        
        GroundTruthGenerator.create_ground_truth(
            query_images,
            search_library_dir,
            matches_map,
            output_file
        )


class GroundTruthValidator:
    """Validate ground truth files."""
    
    @staticmethod
    def validate_file(gt_file: str) -> bool:
        """
        Validate ground truth file structure.
        
        Returns:
            True if valid, raises exception otherwise
        """
        with open(gt_file, 'r') as f:
            gt = json.load(f)
        
        # Check version
        if 'ground_truth_version' not in gt:
            raise ValueError("Missing 'ground_truth_version'")
        
        if gt['ground_truth_version'] != 1:
            raise ValueError(f"Unsupported version: {gt['ground_truth_version']}")
        
        # Check test cases
        if 'test_cases' not in gt or not gt['test_cases']:
            raise ValueError("Missing or empty 'test_cases'")
        
        for i, test_case in enumerate(gt['test_cases']):
            if 'id' not in test_case:
                raise ValueError(f"test_case[{i}] missing 'id'")
            if 'query_images_dir' not in test_case:
                raise ValueError(f"test_case[{i}] missing 'query_images_dir'")
            if 'search_library' not in test_case:
                raise ValueError(f"test_case[{i}] missing 'search_library'")
            if 'matches' not in test_case or not test_case['matches']:
                raise ValueError(f"test_case[{i}] missing or empty 'matches'")
            
            # Check matches
            for j, match in enumerate(test_case['matches']):
                if 'query' not in match:
                    raise ValueError(f"test_case[{i}].matches[{j}] missing 'query'")
                if 'expected_matches' not in match or not match['expected_matches']:
                    raise ValueError(f"test_case[{i}].matches[{j}] missing or empty 'expected_matches'")
        
        print(f"✓ Ground truth file valid: {gt_file}")
        return True
    
    @staticmethod
    def check_file_existence(gt_file: str) -> Dict[str, Any]:
        """
        Check if all referenced files exist.
        
        Returns:
            Dict with findings
        """
        with open(gt_file, 'r') as f:
            gt = json.load(f)
        
        missing = {
            'query_images': [],
            'library_images': [],
            'expected_matches': []
        }
        
        for test_case in gt['test_cases']:
            query_dir = test_case['query_images_dir']
            lib_dir = test_case['search_library']
            
            for match in test_case['matches']:
                query_path = os.path.join(query_dir, match['query'])
                if not os.path.exists(query_path):
                    missing['query_images'].append(query_path)
                
                for expected in match['expected_matches']:
                    exp_path = os.path.join(lib_dir, expected)
                    if not os.path.exists(exp_path):
                        missing['expected_matches'].append(exp_path)
        
        # Check library dir
        if not os.path.isdir(test_case['search_library']):
            missing['library_images'].append(test_case['search_library'])
        
        return missing
