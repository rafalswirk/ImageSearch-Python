"""Pydantic models for API request and response schemas."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MatchResultResponse(BaseModel):
    """Response model for a single match result."""
    name: str = Field(..., description="Filename of the matched image")
    path: str = Field(..., description="Full path to the matched image")
    score: float = Field(..., ge=0, le=100, description="Match score (0-100, 100=perfect match)")
    details: Dict[str, Any] = Field(default_factory=dict, description="Matcher-specific metadata")


class ErrorDetail(BaseModel):
    """Error detail for failed comparisons."""
    path: Optional[str] = Field(None, description="Path to the image that failed")
    error: str = Field(..., description="Error message")


class SearchResponse(BaseModel):
    """Response model for /search endpoint."""
    search_id: str = Field(..., description="Unique identifier for this search (for visualization)")
    input_image: str = Field(..., description="Path to the input/query image")
    matcher_type: str = Field(..., description="Matcher algorithm used (phash or sift)")
    total_compared: int = Field(..., ge=0, description="Total number of images compared")
    max_results: int = Field(..., ge=1, description="Maximum number of results returned")
    success_rate: float = Field(..., ge=0, le=100, description="Percentage of successful comparisons")
    results: List[MatchResultResponse] = Field(..., description="List of match results, sorted by score")
    errors: List[ErrorDetail] = Field(default_factory=list, description="List of errors from failed comparisons")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Matcher configuration and metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "search_id": "550e8400-e29b-41d4-a716-446655440000",
                "input_image": "/tmp/query.jpg",
                "matcher_type": "phash",
                "total_compared": 100,
                "max_results": 5,
                "success_rate": 98.0,
                "results": [
                    {
                        "name": "image1.jpg",
                        "path": "/data/image1.jpg",
                        "score": 98.5,
                        "details": {"distance": 2}
                    }
                ],
                "errors": [],
                "metadata": {"hash_size": 10, "threshold": 12}
            }
        }


class SearchInfoResponse(BaseModel):
    """Response model for /search/{search_id}/info endpoint."""
    search_id: str = Field(..., description="Unique identifier for this search")
    matcher_type: str = Field(..., description="Matcher algorithm used")
    max_rank: int = Field(..., ge=0, description="Maximum available rank for visualization (1 to max_rank)")
    total_compared: int = Field(..., ge=0, description="Total number of images compared")
    created_at: str = Field(..., description="ISO 8601 timestamp when search was created")
    
    class Config:
        json_schema_extra = {
            "example": {
                "search_id": "550e8400-e29b-41d4-a716-446655440000",
                "matcher_type": "phash",
                "max_rank": 5,
                "total_compared": 100,
                "created_at": "2026-02-20T10:30:45.123456"
            }
        }


class ExifResponse(BaseModel):
    """Response model for /search/{search_id}/exif/{rank} endpoint."""
    filename: str = Field(..., description="Filename of the matched image")
    camera: str = Field("", description="Camera make/model, if available")
    taken_at: str = Field("", description="Photo date/time (if available)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "filename": "image1.jpg",
                "camera": "Canon EOS 6D",
                "taken_at": "2024:07:19 10:45:12"
            }
        }
