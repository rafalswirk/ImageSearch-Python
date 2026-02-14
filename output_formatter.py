"""Output formatter for displaying match results."""

from typing import Optional
from match_result import MatchOutput, MatchResult


class OutputFormatter:
    """Formats and displays image matching results in a consistent way."""
    
    def __init__(self, show_errors: bool = True, show_metadata: bool = True):
        """Initialize formatter.
        
        Args:
            show_errors: Whether to display error messages
            show_metadata: Whether to display metadata information
        """
        self.show_errors = show_errors
        self.show_metadata = show_metadata
    
    def format_header(self, match_output: MatchOutput) -> str:
        """Format the header section.
        
        Args:
            match_output: The match output to format
            
        Returns:
            Formatted header string
        """
        lines = []
        lines.append("=" * 70)
        lines.append(f"IMAGE SEARCH - {match_output.matcher_type.upper()} MATCHER")
        lines.append("=" * 70)
        lines.append(f"Input image: {match_output.input_image}")
        lines.append(f"Images compared: {match_output.total_compared}")
        lines.append(f"Successful matches: {len(match_output.results)}")
        
        if match_output.has_errors():
            lines.append(f"Errors: {len(match_output.errors)}")
        
        return "\n".join(lines)
    
    def format_metadata(self, match_output: MatchOutput) -> Optional[str]:
        """Format metadata section if available.
        
        Args:
            match_output: The match output to format
            
        Returns:
            Formatted metadata string or None
        """
        if not self.show_metadata or not match_output.metadata:
            return None
        
        lines = []
        lines.append("\n" + "-" * 70)
        lines.append("MATCHER DETAILS")
        lines.append("-" * 70)
        
        for key, value in match_output.metadata.items():
            lines.append(f"  {key}: {value}")
        
        return "\n".join(lines)
    
    def format_result(self, result: MatchResult, rank: int, total: int) -> str:
        """Format a single match result.
        
        Args:
            result: The match result to format
            rank: Rank of this result (1-based)
            total: Total number of results being shown
            
        Returns:
            Formatted result string
        """
        lines = []
        
        # Determine match status based on score
        if result.score >= 90:
            status = "✓ EXCELLENT"
        elif result.score >= 70:
            status = "✓ GOOD"
        elif result.score >= 50:
            status = "○ FAIR"
        else:
            status = "✗ POOR"
        
        lines.append(f"[{rank}/{total}] {result.name}")
        lines.append(f"  Status: {status}")
        lines.append(f"  Score: {result.score:.1f}%")
        lines.append(f"  Path: {result.path}")
        
        # Add matcher-specific details if available
        if result.details:
            for key, value in result.details.items():
                lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        return "\n".join(lines)
    
    def format_results_section(self, match_output: MatchOutput, max_results: Optional[int] = None) -> str:
        """Format all results section.
        
        Args:
            match_output: The match output to format
            max_results: Maximum number of results to show (defaults to match_output.max_results)
            
        Returns:
            Formatted results string
        """
        if max_results is None:
            max_results = match_output.max_results
        
        top_results = match_output.get_top_results(max_results)
        
        if not top_results:
            return "\n\nNo matching results found."
        
        lines = []
        lines.append("\n" + "=" * 70)
        lines.append(f"TOP {len(top_results)} MATCH{'ES' if len(top_results) != 1 else ''}")
        lines.append("=" * 70)
        lines.append("")
        
        for idx, result in enumerate(top_results, 1):
            if idx > 1:
                lines.append("")  # Blank line between results
            lines.append(self.format_result(result, idx, len(top_results)))
        
        return "\n".join(lines)
    
    def format_errors(self, match_output: MatchOutput) -> Optional[str]:
        """Format errors section if any errors occurred.
        
        Args:
            match_output: The match output to format
            
        Returns:
            Formatted errors string or None
        """
        if not self.show_errors or not match_output.has_errors():
            return None
        
        lines = []
        lines.append("\n" + "-" * 70)
        lines.append(f"ERRORS ({len(match_output.errors)})")
        lines.append("-" * 70)
        
        for error_info in match_output.errors:
            path = error_info.get('path', 'unknown')
            error = error_info.get('error', 'unknown error')
            lines.append(f"  ✗ {path}: {error}")
        
        return "\n".join(lines)
    
    def format_summary(self, match_output: MatchOutput) -> str:
        """Format a summary footer.
        
        Args:
            match_output: The match output to format
            
        Returns:
            Formatted summary string
        """
        lines = []
        lines.append("\n" + "=" * 70)
        lines.append("SUMMARY")
        lines.append("=" * 70)
        
        success_rate = match_output.get_success_rate()
        lines.append(f"Success rate: {success_rate:.1f}%")
        
        if match_output.results:
            best = match_output.results[0]
            lines.append(f"Best match: {best.name} ({best.score:.1f}%)")
        
        return "\n".join(lines)
    
    def format_complete(self, match_output: MatchOutput, max_results: Optional[int] = None) -> str:
        """Format complete output with all sections.
        
        Args:
            match_output: The match output to format
            max_results: Maximum number of results to show
            
        Returns:
            Complete formatted output string
        """
        sections = []
        
        # Header
        sections.append(self.format_header(match_output))
        
        # Metadata (if available)
        metadata = self.format_metadata(match_output)
        if metadata:
            sections.append(metadata)
        
        # Results
        sections.append(self.format_results_section(match_output, max_results))
        
        # Errors (if any)
        errors = self.format_errors(match_output)
        if errors:
            sections.append(errors)
        
        # Summary
        sections.append(self.format_summary(match_output))
        
        return "\n".join(sections)
    
    def print_results(self, match_output: MatchOutput, max_results: Optional[int] = None):
        """Print formatted results to console.
        
        Args:
            match_output: The match output to format and print
            max_results: Maximum number of results to show
        """
        print(self.format_complete(match_output, max_results))


class CompactFormatter(OutputFormatter):
    """Compact formatter that shows only essential information."""
    
    def __init__(self):
        """Initialize compact formatter."""
        super().__init__(show_errors=False, show_metadata=False)
    
    def format_result(self, result: MatchResult, rank: int, total: int) -> str:
        """Format a single result in compact form."""
        return f"{rank}. {result.name} - {result.score:.1f}% - {result.path}"
    
    def format_complete(self, match_output: MatchOutput, max_results: Optional[int] = None) -> str:
        """Format complete output in compact form."""
        if max_results is None:
            max_results = match_output.max_results
        
        top_results = match_output.get_top_results(max_results)
        
        lines = []
        lines.append(f"Results for: {match_output.input_image}")
        lines.append(f"Matcher: {match_output.matcher_type.upper()}")
        lines.append("")
        
        for idx, result in enumerate(top_results, 1):
            lines.append(self.format_result(result, idx, len(top_results)))
        
        return "\n".join(lines)
