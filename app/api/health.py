from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.db.session import ping_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> JSONResponse:
    db_ok = ping_db()
    return JSONResponse(
        status_code=200 if db_ok else 503,
        content={"status": "ok" if db_ok else "degraded", "database": db_ok},
    )
