"""Helpers for serializing match results to JSON-safe structures."""

from typing import Any, Dict

import numpy as np

from match_result import MatchOutput
from api_models import SearchResponse, MatchResultResponse, ErrorDetail


_UNSERIALIZABLE_KEYS = {"input_keypoints", "input_descriptors"}


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return _sanitize_dict(value)
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return None


def _sanitize_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = {}
    for key, value in data.items():
        if key in _UNSERIALIZABLE_KEYS:
            continue
        safe_value = _sanitize_value(value)
        if safe_value is not None:
            sanitized[key] = safe_value
    return sanitized


def match_output_to_response(output: MatchOutput, search_id: str) -> SearchResponse:
    """Convert MatchOutput to SearchResponse model."""
    top_results = output.get_top_results()
    
    results = [
        MatchResultResponse(
            name=result.name,
            path=result.path,
            score=result.score,
            details=_sanitize_dict(result.details or {})
        )
        for result in top_results
    ]
    
    errors = [
        ErrorDetail(
            path=err.get("path"),
            error=err.get("error", str(err))
        )
        for err in (output.errors or [])
    ]
    
    return SearchResponse(
        search_id=search_id,
        input_image=output.input_image,
        matcher_type=output.matcher_type,
        total_compared=output.total_compared,
        max_results=output.max_results,
        success_rate=output.get_success_rate(),
        results=results,
        errors=errors,
        metadata=_sanitize_dict(output.metadata or {})
    )
