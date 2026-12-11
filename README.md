# pdf2RAG

pdf2RAG turns PDFs into source-linked Markdown and JSON for document review
and retrieval-augmented generation (RAG). It provides a Python CLI and a
local web interface backed by NVIDIA Nemotron Parse and optional Omni review.

## Features

- Queue multiple PDFs or import shared and authorized Google Drive PDFs directly.
- Process pages in order, split oversized page images, and resume from checkpoints.
- Keep raw provider responses, page images, and page coordinates alongside the exports.
- Review OCR corrections, excluded blocks, and missing text before approving evidence.
- Export clean Markdown, preservation JSON, and source-linked JSONL. Build a local
  SQLite search index from reviewed evidence.

## Install

Python 3.12 or newer is required.

```console
python -m venv .venv
```

Activate with `. .venv/bin/activate` on macOS/Linux or
`& .\.venv\Scripts\Activate.ps1` in PowerShell, then run:

```console
python -m pip install -e ".[web]"
pdf2rag --help
```

## Local web app

```console
pdf2rag serve
```

Open [http://localhost:8765/](http://localhost:8765/). Enter an NVIDIA API key
or set `NVIDIA_API_KEY` in the process environment. Upload one or more PDFs,
or choose **Google Drive**. For private Drive files, enable the Drive API in
Google Cloud and configure a web OAuth client with `http://localhost:8765`
as an authorized JavaScript origin. Supply its client ID through
`PDF2RAG_GOOGLE_CLIENT_ID` or the app's Drive settings. Review flagged pages,
then download the exports from the job card or review view.

To filter known publisher marks in page margins, optionally set
`PDF2RAG_DECORATIVE_BRANDS` to a comma-separated list of names. The raw
extraction and source coordinates remain available.

## CLI examples

```console
pdf2rag inspect example.pdf
pdf2rag parse example.pdf --pages 1-3
pdf2rag parse example.pdf --resume
pdf2rag review-init <document_id>
pdf2rag rag-index chunks.jsonl data/output/rag.sqlite
pdf2rag rag-search data/output/rag.sqlite "example query"
```

`parse` defaults to physical page 1. `--resume` considers all pages unless
a selection is supplied. By default, the RAG index accepts verified chunks.
Review status and physical page references are retained in the export.

## Credentials and document data

Set credentials in the process environment or use the web form. The CLI does
not automatically load dotenv files. The default app binds to loopback.
Cloud extraction and Omni review send selected page images and, where
applicable, extracted text to the configured provider. Use documents you are
authorized to process. Keep source PDFs, credentials, raw responses, and
generated datasets in private storage. Default processing outputs are under
the Git-ignored `data/output/` directory.

## Development

```console
python -m pip install -e ".[dev,web]"
python -m pytest -q
python -m ruff check src tests
```

Tests use synthetic fixtures and mocked provider responses. See the
[architecture](docs/ARCHITECTURE.md), [data contract](docs/DATA_CONTRACT.md),
and [roadmap](docs/ROADMAP.md).
