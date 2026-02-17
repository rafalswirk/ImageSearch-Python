"""
Reporting utilities for parameter sweep results.

Generates CSV, JSON, and HTML reports from sweep results.
"""

import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

from parameter_sweep import TestResult


class SweepReporter:
    """Generate reports from parameter sweep results."""
    
    def __init__(self, results: List[TestResult], output_dir: str = 'sweep_results'):
        """
        Initialize reporter.
        
        Args:
            results: List of TestResult objects
            output_dir: Directory to save reports
        """
        self.results = results
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
    
    def to_csv(self, filename: str = None) -> str:
        """
        Export results to CSV.
        
        Args:
            filename: Output filename (default: sweep_results.csv)
            
        Returns:
            Path to created file
        """
        if filename is None:
            filename = 'sweep_results.csv'
        
        filepath = os.path.join(self.output_dir, filename)
        
        if not self.results:
            print(f"⚠️  No results to export")
            return filepath
        
        # Get all fields from first result
        first_dict = self.results[0].to_dict()
        fieldnames = list(first_dict.keys())
        # Add found_matches count
        fieldnames.insert(fieldnames.index('found_matches_count') + 1, 'found_match_names')
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in self.results:
                row = result.to_dict()
                # Add found match names
                match_names = '; '.join([m[0] for m in result.found_matches])
                row['found_match_names'] = match_names
                writer.writerow(row)
        
        print(f"✓ CSV report created: {filepath}")
        return filepath
    
    def to_json(self, filename: str = None) -> str:
        """
        Export results to JSON.
        
        Args:
            filename: Output filename (default: sweep_results.json)
            
        Returns:
            Path to created file
        """
        if filename is None:
            filename = 'sweep_results.json'
        
        filepath = os.path.join(self.output_dir, filename)
        
        results_data = {
            'export_date': datetime.now().isoformat(),
            'total_tests': len(self.results),
            'matchers': list(set(r.matcher_type for r in self.results)),
            'results': [r.to_dict() for r in self.results]
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"✓ JSON report created: {filepath}")
        return filepath
    
    def to_html(self, filename: str = None) -> str:
        """
        Export results to HTML with charts.
        
        Args:
            filename: Output filename (default: sweep_results.html)
            
        Returns:
            Path to created file
        """
        if filename is None:
            filename = 'sweep_results.html'
        
        filepath = os.path.join(self.output_dir, filename)
        
        # Group by matcher type
        by_matcher = {}
        for result in self.results:
            if result.matcher_type not in by_matcher:
                by_matcher[result.matcher_type] = []
            by_matcher[result.matcher_type].append(result)
        
        html = self._generate_html(by_matcher)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"✓ HTML report created: {filepath}")
        return filepath
    
    def _generate_html(self, by_matcher: Dict[str, List[TestResult]]) -> str:
        """Generate HTML content."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        html_parts = []
        html_parts.append(f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Parameter Sweep Results</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #0066cc;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #0066cc;
            margin-top: 30px;
        }}
        .summary {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin: 20px 0;
        }}
        th {{
            background: #0066cc;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{
            background: #f9f9f9;
        }}
        .metric-good {{ color: #28a745; font-weight: bold; }}
        .metric-ok {{ color: #ffc107; }}
        .metric-bad {{ color: #dc3545; }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }}
        .stat-box {{
            background: white;
            padding: 15px;
            border-radius: 6px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            border-left: 4px solid #0066cc;
        }}
        .stat-label {{
            font-size: 12px;
            color: #666;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .stat-value {{
            font-size: 24px;
            color: #333;
            font-weight: bold;
            margin-top: 5px;
        }}
    </style>
</head>
<body>
    <h1>📊 Parameter Sweep Results</h1>
    <p>Generated: {timestamp}</p>
""")
        
        # Summary stats
        html_parts.append("<div class='summary'>")
        html_parts.append("<h2>Summary</h2>")
        html_parts.append("<div class='stats-grid'>")
        html_parts.append(f"<div class='stat-box'><div class='stat-label'>Total Tests</div><div class='stat-value'>{len(self.results)}</div></div>")
        html_parts.append(f"<div class='stat-box'><div class='stat-label'>Matchers</div><div class='stat-value'>{len(by_matcher)}</div></div>")
        
        avg_f1 = sum(r.f1_score for r in self.results) / len(self.results) if self.results else 0
        html_parts.append(f"<div class='stat-box'><div class='stat-label'>Avg F1 Score</div><div class='stat-value'>{avg_f1:.3f}</div></div>")
        
        best_result = max(self.results, key=lambda r: r.f1_score) if self.results else None
        html_parts.append(f"<div class='stat-box'><div class='stat-label'>Best F1 Score</div><div class='stat-value'>{best_result.f1_score:.3f}</div></div>")
        html_parts.append("</div>")
        html_parts.append("</div>")
        
        # Results by matcher
        for matcher_type, results in by_matcher.items():
            html_parts.append(f"<h2>{matcher_type.upper()} Results</h2>")
            
            # Sort by F1 score
            sorted_results = sorted(results, key=lambda r: r.f1_score, reverse=True)
            
            html_parts.append("<table>")
            html_parts.append("""
                <tr>
                    <th>Test Case</th>
                    <th>Query</th>
                    <th>Parameters</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1 Score</th>
                    <th>TP/FP/FN</th>
                    <th>Time (s)</th>
                </tr>
            """)
            
            for result in sorted_results:
                f1_class = 'metric-good' if result.f1_score >= 0.7 else ('metric-ok' if result.f1_score >= 0.4 else 'metric-bad')
                params_str = ', '.join(f"{k}={v}" for k, v in sorted(result.parameters.items()))
                
                html_parts.append(f"""
                    <tr>
                        <td>{result.test_case_id}</td>
                        <td>{result.query_image}</td>
                        <td><small>{params_str}</small></td>
                        <td>{result.precision:.3f}</td>
                        <td>{result.recall:.3f}</td>
                        <td class='{f1_class}'>{result.f1_score:.3f}</td>
                        <td>{result.true_positives}/{result.false_positives}/{result.false_negatives}</td>
                        <td>{result.execution_time:.4f}</td>
                    </tr>
                """)
            
            html_parts.append("</table>")
        
        html_parts.append("</body></html>")
        
        return "\n".join(html_parts)
    
    def print_summary(self):
        """Print text summary to console."""
        if not self.results:
            print("No results to summarize")
            return
        
        print("\n" + "="*80)
        print("PARAMETER SWEEP SUMMARY")
        print("="*80)
        
        # Group by matcher
        by_matcher = {}
        for result in self.results:
            if result.matcher_type not in by_matcher:
                by_matcher[result.matcher_type] = []
            by_matcher[result.matcher_type].append(result)
        
        for matcher_type, results in sorted(by_matcher.items()):
            print(f"\n{matcher_type.upper()}")
            print("-" * 80)
            
            f1_scores = [r.f1_score for r in results]
            avg_f1 = sum(f1_scores) / len(f1_scores)
            best = max(results, key=lambda r: r.f1_score)
            
            print(f"Total tests: {len(results)}")
            print(f"Avg F1: {avg_f1:.4f}")
            print(f"Best F1: {best.f1_score:.4f}")
            print(f"\nBest Parameters:")
            for k, v in sorted(best.parameters.items()):
                print(f"  {k}: {v}")
            print(f"Details: Precision={best.precision:.4f}, Recall={best.recall:.4f}, Time={best.execution_time:.4f}s")
        
        print("\n" + "="*80)
