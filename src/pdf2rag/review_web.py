import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from filelock import FileLock
from pydantic import BaseModel, Field

from pdf2rag.clean_markdown import CLEAN_MARKDOWN
from pdf2rag.review import (
    STATE_FILE,
    approve_page,
    final_directory,
    finalize_review,
    load_review,
)
from pdf2rag.storage import write_json
from pdf2rag.verified_export import PRESERVATION, RAG_JSON, RAG_MARKDOWN

DOCUMENT_ID = re.compile(r"[a-f0-9]{64}")
RUN_ID = re.compile(r"\d{8}T\d{12}Z-[a-f0-9]{32}")
FINAL_FILES = {
    "markdown": "document.final.md",
    "json": "document.final.json",
    "rag": "chunks.jsonl",
}
VERIFIED_FILES = {
    "preservation": PRESERVATION,
    "rag-json": RAG_JSON,
    "rag-markdown": RAG_MARKDOWN,
}


class PageUpdate(BaseModel):
    text: str = Field(max_length=250_000)
    revision: int = Field(ge=0)
    confirmed_blank: bool = False
    active_seconds: int | None = Field(default=None, ge=0)


def install_review_routes(app: FastAPI, roots: tuple[Path, ...]) -> None:
    roots = tuple(dict.fromkeys(root.resolve() for root in roots))

    def find_run(document_id: str, run_id: str) -> Path:
        if not DOCUMENT_ID.fullmatch(document_id) or not RUN_ID.fullmatch(run_id):
            raise HTTPException(404)
        for root in roots:
            run = (root / document_id / run_id).resolve()
            if run.is_relative_to(root) and (run / STATE_FILE).is_file():
                return run
        raise HTTPException(404)

    @app.get("/api/review")
    def collection():
        entries = {}
        for root in roots:
            for path in root.glob(f"*/*/{STATE_FILE}"):
                document_id, run_id = path.parent.parent.name, path.parent.name
                try:
                    item = load_review(find_run(document_id, run_id))
                except (OSError, ValueError, HTTPException):
                    continue
                if (item.document_id, item.run_id) != (document_id, run_id):
                    continue
                entries[run_id, document_id] = {
                    "document_id": document_id,
                    "run_id": run_id,
                    "name": item.name,
                    "pending": sum(page.status == "pending" for page in item.pages),
                }
        return {"documents": [entries[key] for key in sorted(entries, reverse=True)]}

    @app.get("/api/review/{document_id}/{run_id}")
    def document(document_id: str, run_id: str):
        run = find_run(document_id, run_id)
        item = load_review(run)
        return {
            **item.model_dump(exclude={"pages", "history"}),
            "clean_markdown": (run / CLEAN_MARKDOWN).is_file(),
            "verified_downloads": [
                kind
                for kind, filename in VERIFIED_FILES.items()
                if (run / filename).is_file()
            ],
            "pages": [
                {
                    "page_number": page.page_number,
                    "status": page.status,
                    "issue_count": len(page.issues),
                }
                for page in item.pages
            ],
        }

    @app.get("/api/review/{document_id}/{run_id}/clean-markdown")
    def clean_markdown(document_id: str, run_id: str):
        run = find_run(document_id, run_id)
        path = run / CLEAN_MARKDOWN
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(
            path, filename=CLEAN_MARKDOWN, media_type="text/markdown; charset=utf-8"
        )

    @app.get("/api/review/{document_id}/{run_id}/verified/{kind}")
    def verified_download(document_id: str, run_id: str, kind: str):
        run = find_run(document_id, run_id)
        if kind not in VERIFIED_FILES:
            raise HTTPException(404)
        path = run / VERIFIED_FILES[kind]
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, filename=path.name)

    def get_page(run: Path, number: int):
        item = load_review(run)
        page = next((page for page in item.pages if page.page_number == number), None)
        if page is None:
            raise HTTPException(404)
        return item, page

    @app.get("/api/review/{document_id}/{run_id}/pages/{number}")
    def read_page(document_id: str, run_id: str, number: int):
        item, page = get_page(find_run(document_id, run_id), number)
        return {
            **page.model_dump(exclude={"images"}),
            "image_count": len(page.images),
            "revision": item.revision,
            "history": [
                entry for entry in reversed(item.history) if entry.page_number == number
            ],
        }

    @app.get("/api/review/{document_id}/{run_id}/pages/{number}/images/{index}")
    def image(document_id: str, run_id: str, number: int, index: int):
        run = find_run(document_id, run_id)
        _, page = get_page(run, number)
        if not 0 <= index < len(page.images):
            raise HTTPException(404)
        path = (run / page.images[index]).resolve()
        if (
            not path.is_relative_to(run / "rendered")
            or path.suffix != ".png"
            or not path.is_file()
        ):
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png")

    @app.put("/api/review/{document_id}/{run_id}/pages/{number}")
    def approve(document_id: str, run_id: str, number: int, update: PageUpdate):
        run = find_run(document_id, run_id)
        with FileLock(run / ".review.lock"):
            item, page = get_page(run, number)
            if update.revision != item.revision:
                raise HTTPException(409, "Belge değişti. Sayfayı yeniden yükleyin.")
            try:
                approve_page(
                    item,
                    page,
                    update.text,
                    confirmed_blank=update.confirmed_blank,
                    active_seconds=update.active_seconds,
                )
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            write_json(run / STATE_FILE, item)
        return {"revision": item.revision}

    @app.post("/api/review/{document_id}/{run_id}/final")
    def publish(document_id: str, run_id: str):
        run = find_run(document_id, run_id)
        with FileLock(run / ".review.lock"):
            item = load_review(run)
            try:
                path = finalize_review(run, item)
            except ValueError as error:
                raise HTTPException(409, str(error)) from None
            available = [
                key
                for key, filename in FINAL_FILES.items()
                if (path / filename).is_file()
            ]
        return {"revision": item.revision, "formats": available}

    @app.get("/api/review/{document_id}/{run_id}/final/{revision}/{kind}")
    def download(document_id: str, run_id: str, revision: int, kind: str):
        run = find_run(document_id, run_id)
        if revision < 0 or kind not in FINAL_FILES:
            raise HTTPException(404)
        path = final_directory(run, revision) / FINAL_FILES[kind]
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(
            path, filename=path.name, media_type="application/octet-stream"
        )
