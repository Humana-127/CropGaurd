"""
Health and liveness router.
"""

from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    """Return service health status. Used by monitoring and tests."""
    return {"status": "ok"}
