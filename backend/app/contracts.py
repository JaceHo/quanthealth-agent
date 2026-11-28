"""Minimal API envelope for the public agent kit."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class ApiResponse(BaseModel):
    ok: bool = True
    data: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None
