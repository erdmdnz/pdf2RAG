"""Loopback web interface backed by a single PDF processing worker."""

import os
import re
from asyncio import Lock as AsyncLock
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pdf2rag.audit import audit_run
from pdf2rag.chunks import export_chunks
from pdf2rag.clean_markdown import CLEAN_MARKDOWN, export_clean_markdown
from pdf2rag.config import DEFAULT_MODEL, Settings
from pdf2rag.google_settings import google_client
from pdf2rag.ingestion import read_source
from pdf2rag.models import Manifest
from pdf2rag.providers.google_drive import download_pdf, list_pdfs
from pdf2rag.providers.nvidia_parse import NvidiaParseClient
from pdf2rag.refinement import refine_run
from pdf2rag.review import initialize_review
from pdf2rag.review_web import install_review_routes
from pdf2rag.runner import run_parse
from pdf2rag.verified_export import (
    PRESERVATION,
    RAG_JSON,
    RAG_MARKDOWN,
    export_verified_document,
)

ASSETS = Path(__file__).parent / "web_assets"
CHUNK_BYTES = 8 * 1024 * 1024
MAX_UPLOAD = 4 * 1024 * 1024 * 1024
MAX_FILES = 16
MAX_ACTIVE = 4
UPLOAD_TTL = 15 * 60
DOWNLOADS = {
    "markdown": "document.full.md",
    "clean_markdown": CLEAN_MARKDOWN,
    "preservation": PRESERVATION,
    "rag_json": RAG_JSON,
    "rag_markdown": RAG_MARKDOWN,
    "json": "document.structured.json",
    "manifest": "manifest.json",
    "audit": "extraction_report.json",
    "cleaned": "document.cleaned.json",
    "rag": "chunks.jsonl",
}


class UploadOptions(BaseModel):
    dpi: int = Field(default=150, ge=72, le=600)
    batch_pages: int = Field(default=20, ge=1, le=100)
    refine: bool = True


class UploadFileSpec(BaseModel):
    name: str
    size: int = Field(gt=0, le=MAX_UPLOAD, strict=True)


class UploadSpec(UploadOptions):
    files: list[UploadFileSpec] = Field(min_length=1, max_length=MAX_FILES)


class Credential(BaseModel):
    api_key: str | None = Field(default=None, pattern=r"^[!-~]{1,512}$")


class DriveUpload(UploadOptions, Credential):
    links: list[str] = Field(min_length=1, max_length=MAX_FILES)
    token: str | None = Field(default=None, pattern=r"^[!-~]{1,4096}$")


class DriveList(BaseModel):
    token: str = Field(pattern=r"^[!-~]{1,4096}$")
    page: str | None = Field(default=None, max_length=2048)


@dataclass
class StagedUpload:
    directory: TemporaryDirectory
    spec: UploadSpec
    paths: list[Path]
    offsets: list[int]
    touched: float = field(default_factory=monotonic)
    lock: AsyncLock = field(default_factory=AsyncLock)


async def bounded_body(request: Request, maximum: int) -> bytes:
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > maximum:
            raise HTTPException(413, "Yükleme parçası çok büyük.")
        content.extend(chunk)
    return bytes(content)


class FileJob(BaseModel):
    name: str
    state: str = "queued"
    counts: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
    audit_findings: int | None = None


def create_app(
    output: Path = Path("data/output"), *, review_roots: tuple[Path, ...] = ()
) -> FastAPI:
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf2rag")
    guard = Lock()
    jobs: dict[str, list[FileJob]] = {}
    runs: dict[tuple[str, int], Path] = {}
    staged: dict[str, StagedUpload] = {}
    active = 0
    server_key = os.environ.get("NVIDIA_API_KEY", "").strip()

    def nvidia_key(supplied: str | None) -> str:
        key = supplied or server_key
        if not key:
            raise HTTPException(400, "Geçerli bir NVIDIA API anahtarı girin.")
        return key

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            for upload in staged.values():
                upload.directory.cleanup()
            worker.shutdown()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    install_review_routes(app, (output, *review_roots))

    def process(
        job_id: str,
        directory: TemporaryDirectory,
        paths: list[Path],
        options: UploadOptions,
        credential: str,
    ) -> None:
        nonlocal active
        try:
            settings = Settings(
                dpi=options.dpi,
                endpoint=f"https://ai.api.nvidia.com/v1/retrieval/{DEFAULT_MODEL}/parse",
            )
            with NvidiaParseClient(settings, credential) as client:
                for index, (path, item) in enumerate(
                    zip(paths, jobs[job_id], strict=True)
                ):
                    with guard:
                        item.state = "processing"

                    def report_progress(
                        manifest: Manifest, item: FileJob = item
                    ) -> None:
                        with guard:
                            item.counts = dict(
                                Counter(
                                    record.status for record in manifest.pages.values()
                                )
                            )

                    try:
                        run, manifest = run_parse(
                            path,
                            output,
                            "all",
                            settings,
                            client,
                            batch_pages=options.batch_pages,
                            resume=True,
                            staged_source=True,
                            report_progress=report_progress,
                        )
                    except (ValueError, OSError, RuntimeError):
                        with guard:
                            item.state, item.error = (
                                "failed",
                                "PDF açılamadı veya çıktı yazılamadı.",
                            )
                        continue
                    counts = dict(
                        Counter(record.status for record in manifest.pages.values())
                    )
                    report = None
                    try:
                        report = audit_run(run, manifest, path, staged_source=True)
                        audit_findings = sum(
                            finding.severity != "info" for finding in report.findings
                        )
                        audit_error = any(
                            finding.severity == "error" for finding in report.findings
                        )
                    except (ValueError, OSError, RuntimeError):
                        audit_findings = None
                        audit_error = True
                    access_error = next(
                        (
                            record.error
                            for record in manifest.pages.values()
                            if record.http_status in {401, 403, 404, 429}
                        ),
                        None,
                    )
                    pending = 0
                    try:
                        refinement = None
                        target = None
                        if options.refine and not access_error:
                            selected = [
                                number
                                for number, record in manifest.pages.items()
                                if record.status in {"EXPORTED", "NEEDS_REVIEW"}
                            ]
                            if selected:
                                target, refinement = refine_run(
                                    run,
                                    manifest,
                                    selected,
                                    credential,
                                    recover_chart_neighbor=True,
                                    workers=3,
                                    retry_format_errors=True,
                                )
                        review = initialize_review(run, manifest, report, refinement)
                        pending = sum(page.status == "pending" for page in review.pages)
                    except (ValueError, OSError, RuntimeError):
                        audit_error = True
                    try:
                        export_chunks(run, manifest, run, refinement)
                        with read_source(path, staged=True) as (source, digest, _):
                            if digest != manifest.source.sha256:
                                raise ValueError("Markdown source hash mismatch")
                            export_clean_markdown(
                                run, manifest, refinement, source=source
                            )
                            export_verified_document(
                                run,
                                manifest,
                                refinement,
                                source=source,
                                refinement_dir=target,
                            )
                    except (ValueError, OSError, RuntimeError):
                        audit_error = True
                    with guard:
                        item.counts = counts
                        item.audit_findings = audit_findings
                        item.state = (
                            "completed"
                            if set(counts) == {"EXPORTED"}
                            and not audit_error
                            and not pending
                            else "review"
                        )
                        item.error = access_error or (
                            "Denetim hatası." if audit_error else None
                        )
                        runs[job_id, index] = run
                        if access_error:
                            for remaining in jobs[job_id][index + 1 :]:
                                remaining.state, remaining.error = (
                                    "skipped",
                                    access_error,
                                )
                    if access_error:
                        break
        finally:
            try:
                directory.cleanup()
            finally:
                with guard:
                    for item in jobs[job_id]:
                        if item.state in {"queued", "processing"}:
                            item.state, item.error = "failed", "İşleme kesildi."
                    active -= 1

    @app.middleware("http")
    async def headers(request: Request, call_next):
        if (
            request.url.path.startswith("/api/")
            and request.method in {"POST", "PUT", "DELETE"}
            and request.headers.get("x-pdf2rag") != "upload"
        ):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Yüklemeyi yerel arayüzden başlatın."}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            "; script-src 'self' https://accounts.google.com/gsi/client"
            "; connect-src 'self' https://accounts.google.com/gsi/"
            "; frame-src https://accounts.google.com/gsi/"
        )
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
        return response

    @app.get("/")
    def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/api/settings")
    def settings():
        return {
            "nvidia_configured": bool(server_key),
            "google_client_id": google_client(output),
        }

    @app.get("/assets/{asset}")
    def static(asset: str):
        if asset not in {"app.css", "app.js", "review.js"}:
            raise HTTPException(404)
        return FileResponse(ASSETS / asset)

    @app.post("/api/uploads", status_code=201)
    async def start_upload(request: Request):
        nonlocal active
        try:
            spec = UploadSpec.model_validate_json(await bounded_body(request, 16_384))
        except ValidationError:
            raise HTTPException(
                400, "Dosya listesi veya iş ayarları geçersiz."
            ) from None
        if sum(file.size for file in spec.files) > MAX_UPLOAD:
            raise HTTPException(413, "Bir yükleme grubu en fazla 4 GiB olabilir.")
        for key, upload in list(staged.items()):
            if monotonic() - upload.touched > UPLOAD_TTL and not upload.lock.locked():
                staged.pop(key).directory.cleanup()
                with guard:
                    active -= 1
        with guard:
            if active >= MAX_ACTIVE:
                raise HTTPException(429, "Kuyruk dolu. Bir iş bitince tekrar deneyin.")
            active += 1
        directory = None
        try:
            directory = TemporaryDirectory(prefix="pdf2rag-upload-")
            paths = []
            for index, file in enumerate(spec.files):
                name = Path(file.name.replace("\\", "/")).name
                if (
                    not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,180}\.pdf', name, re.I)
                    or PureWindowsPath(name).is_reserved()
                ):
                    raise HTTPException(400, "Geçerli bir .pdf dosya adı kullanın.")
                parent = Path(directory.name) / str(index)
                parent.mkdir()
                paths.append(parent / name)
            upload_id = uuid4().hex
            staged[upload_id] = StagedUpload(directory, spec, paths, [0] * len(paths))
            return {"id": upload_id, "chunk_bytes": CHUNK_BYTES}
        except BaseException:
            if directory:
                directory.cleanup()
            with guard:
                active -= 1
            raise

    @app.put("/api/uploads/{upload_id}/files/{index}", status_code=204)
    async def upload_chunk(upload_id: str, index: int, offset: int, request: Request):
        upload = staged.get(upload_id)
        if upload is None or not 0 <= index < len(upload.paths):
            raise HTTPException(404)
        async with upload.lock:
            if upload_id not in staged:
                raise HTTPException(404)
            if offset != upload.offsets[index]:
                raise HTTPException(409, "Dosya parçası sıra dışında geldi.")
            remaining = upload.spec.files[index].size - offset
            chunk = await bounded_body(request, min(remaining, CHUNK_BYTES))
            if not chunk:
                raise HTTPException(400, "Dosya parçası boş.")
            path = upload.paths[index]
            try:
                with path.open("r+b" if path.exists() else "wb") as stream:
                    stream.seek(offset)
                    stream.write(chunk)
                    stream.truncate()
            except OSError:
                raise HTTPException(
                    507, "Geçici dosya yazılamadı. Disk alanını kontrol edin."
                ) from None
            upload.offsets[index] += len(chunk)
            upload.touched = monotonic()

    @app.delete("/api/uploads/{upload_id}", status_code=204)
    async def cancel_upload(upload_id: str):
        nonlocal active
        upload = staged.get(upload_id)
        if upload is None:
            return
        async with upload.lock:
            if staged.pop(upload_id, None) is None:
                return
            try:
                upload.directory.cleanup()
            finally:
                with guard:
                    active -= 1

    @app.post("/api/uploads/{upload_id}/submit", status_code=202)
    async def enqueue(upload_id: str, request: Request):
        upload = staged.get(upload_id)
        if upload is None:
            raise HTTPException(404)
        try:
            credential = Credential.model_validate_json(
                await bounded_body(request, 2048)
            )
        except ValidationError:
            raise HTTPException(400, "Geçerli bir NVIDIA API anahtarı girin.") from None
        key = nvidia_key(credential.api_key)
        async with upload.lock:
            if upload_id not in staged:
                raise HTTPException(404)
            if upload.offsets != [file.size for file in upload.spec.files]:
                raise HTTPException(409, "Önce bütün PDF parçalarını yükleyin.")
            with guard:
                jobs[upload_id] = [FileJob(name=path.name) for path in upload.paths]
            worker.submit(
                process,
                upload_id,
                upload.directory,
                upload.paths,
                upload.spec,
                key,
            )
            staged.pop(upload_id)
            return {"id": upload_id}

    def fetch_drive(spec: DriveUpload, directory: Path) -> list[Path]:
        remaining = MAX_UPLOAD
        paths = []
        with httpx.Client(
            timeout=httpx.Timeout(60, connect=10), trust_env=False
        ) as client:
            for index, link in enumerate(dict.fromkeys(spec.links)):
                folder = directory / str(index)
                folder.mkdir()
                path, size = download_pdf(client, link, folder, remaining, spec.token)
                remaining -= size
                paths.append(path)
        return paths

    def drive_listing(spec: DriveList) -> dict:
        with httpx.Client(timeout=20, trust_env=False) as client:
            return list_pdfs(client, spec.token, spec.page)

    @app.post("/api/drive/files")
    async def drive_files(request: Request):
        try:
            spec = DriveList.model_validate_json(await bounded_body(request, 8192))
            return await run_in_threadpool(drive_listing, spec)
        except ValidationError:
            raise HTTPException(400, "Google Drive oturum bilgisi geçersiz.") from None
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    @app.post("/api/drive", status_code=202)
    async def enqueue_drive(request: Request):
        nonlocal active
        try:
            spec = DriveUpload.model_validate_json(await bounded_body(request, 20_000))
        except ValidationError:
            raise HTTPException(
                400, "Drive bağlantılarını ve anahtar alanlarını kontrol edin."
            ) from None
        key = nvidia_key(spec.api_key)
        with guard:
            if active >= MAX_ACTIVE:
                raise HTTPException(429, "Kuyruk dolu. Bir iş bitince tekrar deneyin.")
            active += 1
        directory = None
        transferred = False
        try:
            directory = TemporaryDirectory(prefix="pdf2rag-drive-")
            paths = await run_in_threadpool(fetch_drive, spec, Path(directory.name))
            job_id = uuid4().hex
            with guard:
                jobs[job_id] = [FileJob(name=path.name) for path in paths]
            options = UploadOptions(
                dpi=spec.dpi, batch_pages=spec.batch_pages, refine=spec.refine
            )
            worker.submit(process, job_id, directory, paths, options, key)
            transferred = True
            return {"id": job_id}
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        except OSError:
            raise HTTPException(507, "Drive dosyaları yerelde yazılamadı.") from None
        finally:
            if not transferred:
                try:
                    if directory is not None:
                        directory.cleanup()
                finally:
                    with guard:
                        active -= 1

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        with guard:
            if job_id not in jobs:
                raise HTTPException(404)
            return {
                "files": [
                    {
                        **item.model_dump(),
                        "downloads": [
                            name
                            for name, filename in DOWNLOADS.items()
                            if (job_id, index) in runs
                            and (runs[job_id, index] / filename).is_file()
                        ],
                    }
                    for index, item in enumerate(jobs[job_id])
                ]
            }

    @app.get("/api/jobs/{job_id}/files/{index}/{kind}")
    def download(job_id: str, index: int, kind: str):
        with guard:
            run = runs.get((job_id, index))
        if not run or kind not in DOWNLOADS:
            raise HTTPException(404)
        path = run / DOWNLOADS[kind]
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(
            path, filename=path.name, media_type="application/octet-stream"
        )

    return app
