"""Bounded same-request reuse for active, unmodified local Codex boards.

Keep only source digests and a weak reference. A manually changed board,
a different face order or a new finish can never serve a previous result.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from hashlib import sha256
from threading import Lock
from typing import Literal
from uuid import uuid4
import weakref

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .bridge import require_studio_origin


router = APIRouter()
_lock = Lock()
_live: OrderedDict[tuple, weakref.ReferenceType] = OrderedDict()
_DIGEST = r"^[a-f0-9]{64}$"


class ReuseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    front_sha256: str = Field(pattern=_DIGEST)
    back_sha256: str | None = Field(default=None, pattern=_DIGEST)
    mode: Literal["osp", "color", "enig"] = "osp"


def remember(state, front: bytes, front_ink: bytes, back: bytes | None,
             back_ink: bytes | None, mode: str) -> None:
    """Called after a new pair has passed normal creation and been committed."""
    if (not front or not front_ink or bool(back) != bool(back_ink)
            or mode not in ("osp", "color", "enig")
            or state.config.top_ink_zones or state.config.bottom_ink_zones):
        return
    key = (sha256(front).hexdigest(), sha256(back).hexdigest() if back else None, mode)
    with _lock:
        _live[key] = weakref.ref(state)
        _live.move_to_end(key)
        while len(_live) > 6:
            _live.popitem(last=False)


@router.post("/api/codex-reuse", dependencies=[Depends(require_studio_origin)])
def reuse(request: ReuseRequest) -> JSONResponse:
    from . import server

    key = (request.front_sha256, request.back_sha256, request.mode)
    with _lock:
        ref = _live.get(key)
        old = ref() if ref is not None else None
        if old is None:
            _live.pop(key, None)
            return JSONResponse({"hit": False})
        with server._SESSIONS_LOCK:
            if server.SESSIONS.get(old.session_id) is not old or old.revision != 1:
                _live.pop(key, None)
                return JSONResponse({"hit": False})
            # Source pixels and the current pipeline output are read-only. The
            # editing API replaces them transactionally and gets fresh caches.
            new = replace(
                old,
                session_id=uuid4().hex[:16],
                config=old.config.model_copy(deep=True),
                top_region_overrides=(),
                bottom_region_overrides=(),
                top_selection_mask=None,
                bottom_selection_mask=None,
                top_selection_undo=[],
                bottom_selection_undo=[],
                top_hotreload=None,
                bottom_hotreload=None,
            )
            # Reuse only completed, immutable proof bytes. The new copy has
            # its own LRU and lock and will generate its own EPRO project IDs.
            with old._artifact_lock:
                new._artifacts.update((k, data) for k, data in old._artifacts.items()
                                      if k[0] == old.revision and k[1] in ("proof", "detail"))
            server.SESSIONS.move_to_end(old.session_id)
            server._put_session(new)
        _live.move_to_end(key)
    return JSONResponse({"hit": True, "state": server._session_summary(new)})
