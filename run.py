"""Entry point to run the AI Object Remover locally."""

from __future__ import annotations

import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=1,  # single process keeps the in-memory queue & model consistent
    )
