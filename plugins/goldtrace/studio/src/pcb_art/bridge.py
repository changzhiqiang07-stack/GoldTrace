"""Single-use, in-memory transfer from the local studio to a paired EDA extension."""

from __future__ import annotations

import re
import secrets
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool


_PAIR_LIFETIME = 120
_TOKEN_LIFETIME = 2 * 60 * 60
_IDLE_LIMIT = 10 * 60
_POLL_LIMIT = 15
_PENDING_LIMIT = 60
_DOWNLOAD_LIMIT = 30
_IMPORT_LIMIT = 300
_HISTORY_LIMIT = 10 * 60
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_LOCAL_ORIGIN = re.compile(r"https?://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?")
_EDA_ORIGINS = {"https://pro.lceda.cn", "https://pro.easyeda.com"}


def _require_local(request: Request) -> None:
    if (not request.client or request.client.host not in _LOCAL_HOSTS
            or request.url.hostname not in _LOCAL_HOSTS):
        raise HTTPException(403, "请从本机访问工作室。")


def require_studio_origin(request: Request) -> None:
    """Protect the pairing code and enqueue operations, including same-site cross-port requests."""
    _require_local(request)
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "请从工作室当前页面操作。")
    if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        raise HTTPException(403, "请从工作室当前页面操作。")


class _ExtensionRoute(APIRoute):
    """Apply CORS to the four extension endpoints only, including their error responses."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            _require_local(request)
            origin = request.headers.get("origin")
            if origin is not None and origin not in _EDA_ORIGINS and not _LOCAL_ORIGIN.fullmatch(origin):
                raise HTTPException(403, "不支持此扩展来源。")
            try:
                response = await handler(request)
            except HTTPException as exc:
                response = JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
            except RequestValidationError:
                response = JSONResponse({"detail": "配对或回执格式不正确。"}, status_code=422)
            response.headers["Cache-Control"] = "no-store"
            response.headers["Vary"] = "Origin"
            if origin:
                response.headers["Access-Control-Allow-Origin"] = origin
            return response

        return guarded


router = APIRouter(prefix="/api/bridge")
_extension = APIRouter(route_class=_ExtensionRoute)


@_extension.options("/pair", include_in_schema=False)
@_extension.options("/next", include_in_schema=False)
@_extension.options("/file/{job_id}", include_in_schema=False)
@_extension.options("/result/{job_id}", include_in_schema=False)
def preflight(request: Request) -> Response:
    headers = {
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type",
    }
    if request.headers.get("origin") and request.headers.get("access-control-request-private-network") == "true":
        headers["Access-Control-Allow-Private-Network"] = "true"
    return Response(status_code=204, headers=headers)


@dataclass
class _Job:
    id: str
    name: str
    data: bytes | None
    deadline: float
    status: str = "pending"
    project: str | None = None
    error: str | None = None

    def public(self) -> dict[str, str]:
        view = {"id": self.id, "status": self.status}
        if self.project:
            view["project"] = self.project
        if self.error:
            view["error"] = self.error
        return view

    def finish(self, now: float, *, project: str | None = None, error: str | None = None) -> None:
        self.data = None
        self.project = project
        self.error = error
        self.status = "success" if project else "error"
        self.deadline = now + _HISTORY_LIMIT


@dataclass
class _State:
    code: str = ""
    code_expires: float = 0
    attempts: int = 0
    retry_at: float = 0
    token: str = ""
    token_expires: float = 0
    last_seen: float = 0
    job: _Job | None = None

    def connected(self, now: float) -> bool:
        # The extension pauses polling while EDA is importing the downloaded file.
        importing = (
            self.job is not None and self.job.status == "importing"
            and self.job.data is None and now < self.job.deadline
        )
        return bool(self.token) and (importing or now - self.last_seen < _POLL_LIMIT)

    def expire(self, now: float) -> None:
        job = self.job
        if job is not None and now >= job.deadline:
            if job.status == "pending" or job.data is not None:
                job.finish(now, error="扩展未及时领取文件，请确认连接后重新发送。")
            elif job.status == "importing":
                job.finish(now, error="未收到导入回执，请先在嘉立创 EDA 检查是否已创建工程。")
            else:
                self.job = None
        # Allow an in-progress import to report back even if its token expires
        # during the EDA operation. Its original deadline still applies.
        if now >= self.token_expires or now - self.last_seen >= _IDLE_LIMIT:
            if not self.job or self.job.status != "importing":
                self.token = ""
        if self.job and self.job.status == "pending" and not self.connected(now):
            self.job.finish(now, error="嘉立创扩展已断开，文件未发送。请重新连接后再试。")

    def authorize(self, request: Request, now: float) -> None:
        self.expire(now)
        incoming = request.headers.get("authorization", "")
        if not self.token or not secrets.compare_digest(incoming.encode(), f"Bearer {self.token}".encode()):
            raise HTTPException(401, "连接已过期或配对无效，请重新配对。")
        self.last_seen = now


_state = _State()
_lock = Lock()


@router.get("/status")
def status(request: Request, response: Response) -> dict:
    require_studio_origin(request)
    response.headers["Cache-Control"] = "no-store"
    with _lock:
        now = monotonic()
        _state.expire(now)
        if not _state.code or now >= _state.code_expires:
            _state.code = f"{secrets.randbelow(100_000_000):08d}"
            _state.code_expires = now + _PAIR_LIFETIME
        return {
            "connected": _state.connected(now),
            "code": _state.code,
            "job": _state.job.public() if _state.job else None,
        }


class _PairRequest(BaseModel):
    code: str = Field(pattern=r"^[0-9]{8}$")


@_extension.post("/pair")
def pair(request: Request, body: _PairRequest) -> dict[str, str]:
    with _lock:
        now = monotonic()
        _state.expire(now)
        if now >= _state.retry_at:
            _state.attempts = 0
            _state.retry_at = now + 60
        if _state.attempts >= 5:
            raise HTTPException(429, "配对尝试过多，请稍后重试。")
        if now >= _state.code_expires or not secrets.compare_digest(_state.code, body.code):
            _state.attempts += 1
            raise HTTPException(403, "配对码错误或已过期，请查看工作室中的新配对码。")
        if _state.job and _state.job.status in ("pending", "importing"):
            raise HTTPException(409, "已有任务正在发送或导入，请等待本次处理完成。")
        _state.attempts = 0
        _state.code = ""
        _state.token = secrets.token_urlsafe(32)
        _state.token_expires = now + _TOKEN_LIFETIME
        _state.last_seen = now
        return {"token": _state.token}


def enqueue(name: str, data: bytes) -> dict[str, str]:
    """Publish one completed EPRO. The caller must guard its studio route with require_studio_origin."""
    with _lock:
        now = monotonic()
        _state.expire(now)
        if not _state.connected(now):
            raise HTTPException(409, "嘉立创扩展尚未连接，请先打开扩展并配对。")
        if _state.job and _state.job.status in ("pending", "importing"):
            raise HTTPException(409, "上一份工程仍在处理中，请等待导入结果。")
        if not data:
            raise HTTPException(400, "无法发送空工程。")
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
        stem = re.sub(r"(?i)\.epro$", "", stem).strip(" .")[:120] or "GoldTrace"
        _state.job = _Job(uuid.uuid4().hex, stem + ".epro", data, now + _PENDING_LIMIT)
        return _state.job.public()


@_extension.get("/next")
def claim(request: Request) -> dict:
    with _lock:
        now = monotonic()
        _state.authorize(request, now)
        job = _state.job
        if not job or job.status != "pending":
            return {"id": None}
        job.status = "importing"
        job.deadline = now + _DOWNLOAD_LIMIT
        return {"id": job.id, "name": job.name}


@_extension.get("/file/{job_id}")
def download(request: Request, job_id: str) -> Response:
    with _lock:
        now = monotonic()
        _state.authorize(request, now)
        job = _state.job
        if not job or job.id != job_id or job.status != "importing" or job.data is None:
            raise HTTPException(410, "文件尚未领取、已经下载或已过期。")
        data, job.data = job.data, None
        job.deadline = now + _IMPORT_LIMIT
        return Response(
            content=data, media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(job.name, safe='')}"},
        )


class _Result(BaseModel):
    success: StrictBool
    project: str | None = Field(default=None, max_length=512)
    error: str | None = Field(default=None, max_length=1024)


@_extension.post("/result/{job_id}")
def result(request: Request, job_id: str, body: _Result) -> dict[str, bool]:
    with _lock:
        now = monotonic()
        _state.authorize(request, now)
        job = _state.job
        if not job or job.id != job_id:
            raise HTTPException(410, "该导入任务已过期。")
        project = (body.project or "").strip() if body.success else None
        if body.success and not project:
            raise HTTPException(422, "成功回执必须包含工程名称。")
        error = None if body.success else (body.error or "").strip() or "嘉立创 EDA 未能导入工程。"
        if job.status != "importing":
            if job.status != "pending" and (job.project, job.error) == (project, error):
                return {"ok": True}
            raise HTTPException(409, "任务尚未领取或已有其他导入结果。")
        if job.data is not None and body.success:
            raise HTTPException(409, "尚未下载工程文件。")
        job.finish(now, project=project, error=error)
        return {"ok": True}


router.include_router(_extension)
