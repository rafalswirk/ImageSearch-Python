"""FastAPI wrapper for image search."""

import asyncio
import io
import os
import tempfile
import uuid
from datetime import datetime
from typing import Dict, Optional

import cv2
import imagehash
from PIL import Image, ExifTags
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from api_models import (
    ExifResponse,
    JobStatus,
    JobStatusResponse,
    PhashCompareRequest,
    PhashCompareResponse,
    PhashGenerateResponse,
    RecentJobsResponse,
    SearchInfoResponse,
    SearchResponse,
    SubmitSearchResponse,
)
from api_serialization import match_output_to_response
from image_file_provider import ImageFileProvider
from image_utils import imread_unicode
from image_visualizer import create_visualizer
from image_search import load_config
from phash_matcher import PerceptualHashMatcher
from sift_matcher import SiftMatcher
from sqlite_cache import SQLiteCache

app = FastAPI(title="Image Search API", version="0.1.0")

CONFIG_PATH = os.getenv("IMAGE_SEARCH_CONFIG", "matcher_config.json")
DATA_DIR = os.getenv("IMAGE_SEARCH_DATA_DIR", "data")
CACHE_BACKEND = os.getenv("IMAGE_SEARCH_CACHE_BACKEND", "sqlite")
CACHE_DB_PATH = os.getenv("IMAGE_SEARCH_CACHE_DB", "image_cache.db")
MAX_STORED_SEARCHES = int(os.getenv("IMAGE_SEARCH_MAX_STORED", "20"))

SEARCH_STORE: Dict[str, Dict[str, object]] = {}
IMAGE_LIST_CACHE: Dict[str, list] = {}
JOB_STORE: Dict[str, Dict] = {}


def _load_config() -> dict:
    config_path = CONFIG_PATH
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)
    return load_config(config_path)


def _get_sqlite_cache() -> Optional[SQLiteCache]:
    if CACHE_BACKEND != "sqlite":
        return None
    return SQLiteCache(db_path=CACHE_DB_PATH)


def _get_image_files(matcher_type: str, config: dict, sqlite_cache: Optional[SQLiteCache]) -> list:
    if matcher_type in IMAGE_LIST_CACHE:
        return IMAGE_LIST_CACHE[matcher_type]

    image_files = []
    if sqlite_cache is not None:
        if matcher_type == "sift":
            sift_config = config.get("sift", {})
            image_files = sqlite_cache.get_cached_sift_paths(
                sift_config.get("nfeatures", 500),
                sift_config.get("contrast_threshold", 0.09),
                sift_config.get("edge_threshold", 9),
            )
        else:
            phash_config = config.get("phash", {})
            image_files = sqlite_cache.get_cached_phash_paths(
                phash_config.get("hash_size", 10)
            )

    if not image_files:
        image_files = ImageFileProvider(DATA_DIR).get_image_paths()

    if not image_files:
        raise HTTPException(status_code=404, detail="No images found in library")

    IMAGE_LIST_CACHE[matcher_type] = image_files
    return image_files


def _build_matcher(matcher_type: str, config: dict, sqlite_cache: Optional[SQLiteCache],
                   threshold_percent: Optional[int]):
    if matcher_type == "sift":
        sift_config = config.get("sift", {})
        match_threshold_percent = threshold_percent
        if match_threshold_percent is None:
            match_threshold_percent = sift_config.get("match_threshold_percent", 20)
        return SiftMatcher(
            nfeatures=sift_config.get("nfeatures", 500),
            contrast_threshold=sift_config.get("contrast_threshold", 0.09),
            edge_threshold=sift_config.get("edge_threshold", 9),
            match_threshold_percent=match_threshold_percent,
        )

    phash_config = config.get("phash", {})
    return PerceptualHashMatcher(
        hash_size=phash_config.get("hash_size", 10),
        threshold=phash_config.get("threshold", 12),
        sqlite_cache=sqlite_cache,
    )


def _store_search(search_id: str, matcher_type: str, matcher, match_output, input_path: str) -> None:
    SEARCH_STORE[search_id] = {
        "matcher_type": matcher_type,
        "matcher": matcher,
        "match_output": match_output,
        "input_path": input_path,
        "created_at": datetime.utcnow(),
    }

    if len(SEARCH_STORE) > MAX_STORED_SEARCHES:
        oldest_id = min(SEARCH_STORE.items(), key=lambda item: item[1]["created_at"])[0]
        SEARCH_STORE.pop(oldest_id, None)


def _read_exif_data(image_path: str) -> dict:
    try:
        with Image.open(image_path) as img:
            exif = img._getexif() or {}
    except Exception:
        return {}

    exif_data = {}
    for key, value in exif.items():
        tag_name = ExifTags.TAGS.get(key, key)
        exif_data[tag_name] = value
    return exif_data


def _get_camera_name(exif_data: dict) -> str:
    make = exif_data.get("Make", "")
    model = exif_data.get("Model", "")
    camera = " ".join(part for part in [make, model] if part).strip()
    return camera


def _get_taken_at(exif_data: dict) -> str:
    return exif_data.get("DateTimeOriginal", "") or exif_data.get("DateTime", "") or ""


def _parse_phash_string(phash_value: str) -> imagehash.ImageHash:
    normalized = phash_value.strip().lower()
    if not normalized:
        raise HTTPException(status_code=400, detail="pHash value cannot be empty")

    try:
        return imagehash.hex_to_hash(normalized)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid pHash string format") from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/phash/generate", response_model=PhashGenerateResponse)
async def generate_phash(image: UploadFile = File(...)) -> PhashGenerateResponse:
    """Generate perceptual hash string from uploaded image."""
    config = _load_config()
    phash_config = config.get("phash", {})
    hash_size = phash_config.get("hash_size", 10)
    threshold = phash_config.get("threshold", 12)

    suffix = os.path.splitext(image.filename or "query.jpg")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(await image.read())
        input_path = temp_file.name

    try:
        matcher = PerceptualHashMatcher(
            hash_size=hash_size,
            threshold=threshold,
            sqlite_cache=None,
        )
        phash = await asyncio.to_thread(matcher.compute_hash, input_path)

        if phash is None:
            raise HTTPException(status_code=400, detail="could not compute pHash for input image")

        return PhashGenerateResponse(phash=str(phash), hash_size=hash_size)
    finally:
        try:
            os.remove(input_path)
        except OSError:
            pass


@app.post("/phash/compare", response_model=PhashCompareResponse)
def compare_phash(payload: PhashCompareRequest) -> PhashCompareResponse:
    """Compare two perceptual hash strings and return match information."""
    hash_1 = _parse_phash_string(payload.phash_1)
    hash_2 = _parse_phash_string(payload.phash_2)

    if hash_1.hash.shape != hash_2.hash.shape:
        raise HTTPException(status_code=400, detail="both pHash strings must have the same hash size")

    hash_size = int(hash_1.hash.shape[0])
    default_threshold = _load_config().get("phash", {}).get("threshold", 12)
    threshold = payload.threshold if payload.threshold is not None else default_threshold

    matcher = PerceptualHashMatcher(hash_size=hash_size, threshold=threshold)
    distance = int(matcher.compare_hashes(hash_1, hash_2))
    score = matcher.calculate_match_score(distance)

    return PhashCompareResponse(
        hash_size=hash_size,
        distance=distance,
        score=score,
        threshold=threshold,
        is_match=matcher.is_match(distance),
    )


@app.post("/search/submit", response_model=SubmitSearchResponse)
async def submit_search(
    query: UploadFile = File(...),
    matcher: str = Form("phash"),
    top_k: int = Form(5),
    threshold: Optional[int] = Form(None),
) -> SubmitSearchResponse:
    """Submit a search job that will run in the background.
    
    Returns immediately with a job_id that can be polled for status and results.
    """
    matcher = matcher.lower()
    if matcher not in {"phash", "sift"}:
        raise HTTPException(status_code=400, detail="matcher must be 'phash' or 'sift'")

    job_id = str(uuid.uuid4())
    
    suffix = os.path.splitext(query.filename or "query.jpg")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(await query.read())
        input_path = temp_file.name

    JOB_STORE[job_id] = {
        "status": JobStatus.PENDING,
        "created_at": datetime.utcnow(),
        "input_path": input_path,
        "matcher": matcher,
        "top_k": top_k,
        "threshold": threshold,
        "error": None,
        "search_id": None,
    }

    asyncio.create_task(_process_search_job(job_id))
    
    return SubmitSearchResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        message="Search job submitted successfully"
    )


async def _process_search_job(job_id: str):
    """Background task to process the search."""
    job = JOB_STORE[job_id]
    job["status"] = JobStatus.PROCESSING
    
    try:
        config = _load_config()
        sqlite_cache = _get_sqlite_cache()
        
        matcher = job["matcher"]
        input_path = job["input_path"]
        top_k = job["top_k"]
        threshold = job["threshold"]
        
        def _run_matching():
            image_files = _get_image_files(matcher, config, sqlite_cache)
            matcher_instance = _build_matcher(matcher, config, sqlite_cache, threshold)
            match_output = matcher_instance.match(input_path, image_files)
            match_output.max_results = top_k
            return matcher_instance, match_output

        matcher_instance, match_output = await asyncio.to_thread(_run_matching)
        
        search_id = str(uuid.uuid4())
        _store_search(search_id, matcher, matcher_instance, match_output, input_path)
        
        job["status"] = JobStatus.COMPLETED
        job["search_id"] = search_id
        job["completed_at"] = datetime.utcnow()
        
    except Exception as e:
        job["status"] = JobStatus.FAILED
        job["error"] = str(e)
        job["completed_at"] = datetime.utcnow()


@app.get("/search/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    """Check the status of a search job.
    
    Poll this endpoint to check if the search has completed.
    Returns the search_id when status is 'completed'.
    """
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail="job_id not found")
    
    job = JOB_STORE[job_id]
    
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        created_at=job["created_at"].isoformat(),
        search_id=job.get("search_id"),
        completed_at=job.get("completed_at").isoformat() if job.get("completed_at") else None,
        error=job.get("error")
    )


@app.get("/search/jobs/recent", response_model=RecentJobsResponse)
def get_recent_jobs(limit: int = 10) -> RecentJobsResponse:
    """Get recent search jobs, ordered by creation time (newest first).
    
    Useful for recovering job_id after app restart.
    """
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
    
    # Sort jobs by created_at (newest first)
    sorted_jobs = sorted(
        JOB_STORE.items(),
        key=lambda x: x[1]["created_at"],
        reverse=True
    )
    
    # Take only the requested limit
    recent_jobs = sorted_jobs[:limit]
    
    # Build response
    job_responses = [
        JobStatusResponse(
            job_id=job_id,
            status=job["status"],
            created_at=job["created_at"].isoformat(),
            search_id=job.get("search_id"),
            completed_at=job.get("completed_at").isoformat() if job.get("completed_at") else None,
            error=job.get("error")
        )
        for job_id, job in recent_jobs
    ]
    
    return RecentJobsResponse(
        jobs=job_responses,
        total=len(job_responses)
    )


@app.get("/search/result/{job_id}", response_model=SearchResponse)
def get_job_result(job_id: str) -> SearchResponse:
    """Get the search results for a completed job.
    
    Only works if the job status is 'completed'.
    """
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail="job_id not found")
    
    job = JOB_STORE[job_id]
    
    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=400, 
            detail=f"Job not completed. Current status: {job['status']}"
        )
    
    search_id = job["search_id"]
    if search_id not in SEARCH_STORE:
        raise HTTPException(status_code=404, detail="search results not found")
    
    data = SEARCH_STORE[search_id]
    match_output = data["match_output"]
    
    return match_output_to_response(match_output, search_id)


@app.post("/search", response_model=SearchResponse)
async def search(
    query: UploadFile = File(...),
    matcher: str = Form("phash"),
    top_k: int = Form(5),
    threshold: Optional[int] = Form(None),
) -> SearchResponse:
    """Search for similar images in the library.
    
    Upload a query image and find the most similar images using the specified matcher algorithm.
    Returns a search_id that can be used to retrieve visualizations of the matches.
    """
    matcher = matcher.lower()
    if matcher not in {"phash", "sift"}:
        raise HTTPException(status_code=400, detail="matcher must be 'phash' or 'sift'")

    config = _load_config()
    sqlite_cache = _get_sqlite_cache()

    suffix = os.path.splitext(query.filename or "query.jpg")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(await query.read())
        input_path = temp_file.name

    def _run_matching():
        image_files = _get_image_files(matcher, config, sqlite_cache)
        matcher_instance = _build_matcher(matcher, config, sqlite_cache, threshold)
        match_output = matcher_instance.match(input_path, image_files)
        match_output.max_results = top_k
        return matcher_instance, match_output

    matcher_instance, match_output = await asyncio.to_thread(_run_matching)

    search_id = str(uuid.uuid4())
    _store_search(search_id, matcher, matcher_instance, match_output, input_path)

    return match_output_to_response(match_output, search_id)


@app.get("/search/{search_id}/info", response_model=SearchInfoResponse)
def search_info(search_id: str) -> SearchInfoResponse:
    """Get information about a stored search result.
    
    Returns metadata about a previous search including the maximum available rank
    for visualization requests.
    """
    if search_id not in SEARCH_STORE:
        raise HTTPException(status_code=404, detail="search_id not found")

    data = SEARCH_STORE[search_id]
    match_output = data["match_output"]
    results = match_output.get_top_results()

    return SearchInfoResponse(
        search_id=search_id,
        matcher_type=data["matcher_type"],
        max_rank=len(results),
        total_compared=match_output.total_compared,
        created_at=data["created_at"].isoformat(),
    )


@app.get("/search/{search_id}/exif/{rank}", response_model=ExifResponse)
def search_exif(search_id: str, rank: int) -> ExifResponse:
    """Get EXIF metadata for a matched image in a stored search."""
    if search_id not in SEARCH_STORE:
        raise HTTPException(status_code=404, detail="search_id not found")

    if rank < 1:
        raise HTTPException(status_code=400, detail="rank must be >= 1")

    data = SEARCH_STORE[search_id]
    match_output = data["match_output"]

    results = match_output.get_top_results()
    if rank > len(results):
        raise HTTPException(status_code=404, detail="rank out of range")

    match_result = results[rank - 1]
    exif_data = _read_exif_data(match_result.path)

    return ExifResponse(
        filename=match_result.name,
        camera=_get_camera_name(exif_data),
        taken_at=_get_taken_at(exif_data)
    )


@app.get("/visualize/{search_id}/{rank}")
def visualize(search_id: str, rank: int) -> StreamingResponse:
    if search_id not in SEARCH_STORE:
        raise HTTPException(status_code=404, detail="search_id not found")

    if rank < 1:
        raise HTTPException(status_code=400, detail="rank must be >= 1")

    data = SEARCH_STORE[search_id]
    match_output = data["match_output"]
    matcher_type = data["matcher_type"]
    matcher = data["matcher"]
    input_path = data["input_path"]

    results = match_output.get_top_results()
    if rank > len(results):
        raise HTTPException(status_code=404, detail="rank out of range")

    input_image = imread_unicode(input_path)
    if input_image is None:
        raise HTTPException(status_code=400, detail="could not load input image")

    match_result = results[rank - 1]
    if matcher_type == "sift":
        visualizer = create_visualizer("sift", matcher=matcher)
    else:
        visualizer = create_visualizer("phash")

    vis_img = visualizer.create_visualization(input_image, match_result, match_output)
    if vis_img is None:
        raise HTTPException(status_code=500, detail="could not create visualization")

    success, encoded = cv2.imencode(".jpg", vis_img)
    if not success:
        raise HTTPException(status_code=500, detail="could not encode visualization")

    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/jpeg")
