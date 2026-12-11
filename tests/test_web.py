import asyncio
from time import monotonic

import httpx
import pytest

pytest.importorskip("fastapi")

from pdf2rag.google_settings import write_google_client  # noqa: E402
from pdf2rag.providers.nvidia_parse import NvidiaParseClient  # noqa: E402
from pdf2rag.web import create_app  # noqa: E402


def test_web_queue_processes_files_in_order(monkeypatch, pdf):
    calls = []

    def handle(request):
        calls.append(request.content)
        assert request.headers["authorization"] == "Bearer sample-key"
        return httpx.Response(
            200,
            json={
                "content": "<x_0><y_0>sample<x_1><y_1><class_Text>",
                "finish_reason": "stop",
                "usage": {"output_tokens": 8},
            },
        )

    monkeypatch.setattr(
        "pdf2rag.web.NvidiaParseClient",
        lambda settings, key: NvidiaParseClient(
            settings, key, transport=httpx.MockTransport(handle)
        ),
    )
    data = pdf.read_bytes()
    monkeypatch.setattr("pdf2rag.web.CHUNK_BYTES", 128)

    async def scenario():
        transport = httpx.ASGITransport(app=create_app(pdf.parent / "output"))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost"
        ) as client:
            assert (await client.get("/")).status_code == 200
            assert (await client.post("/api/uploads")).status_code == 403
            client.headers["X-Pdf2RAG"] = "upload"
            names = ["first.pdf", "second.pdf"]
            start = await client.post(
                "/api/uploads",
                json={
                    "files": [{"name": name, "size": len(data)} for name in names],
                    "batch_pages": 1,
                    "refine": False,
                },
            )
            assert start.status_code == 201, start.text
            upload = "/api/uploads/" + start.json()["id"]
            submit = {"api_key": "sample-key"}
            assert (
                await client.post(upload + "/submit", json=submit)
            ).status_code == 409
            assert (
                await client.put(upload + "/files/0?offset=1", content=b"x")
            ).status_code == 409
            assert (
                await client.put(upload + "/files/0?offset=0", content=b"x" * 129)
            ).status_code == 413
            for index in range(2):
                for offset in range(0, len(data), 128):
                    chunk = await client.put(
                        f"{upload}/files/{index}?offset={offset}",
                        content=data[offset : offset + 128],
                    )
                    assert chunk.status_code == 204, chunk.text
            queued = await client.post(upload + "/submit", json=submit)
            assert queued.status_code == 202, queued.text
            url = "/api/jobs/" + queued.json()["id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                status = (await client.get(url)).json()
                if all(item["state"] == "review" for item in status["files"]):
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail(str(status))
            assert [file["name"] for file in status["files"]] == [
                "first.pdf",
                "second.pdf",
            ]
            assert "sample-key" not in str(status)
            for index in range(2):
                result = await client.get(f"{url}/files/{index}/manifest")
                assert result.json()["page_batches"] == [[1], [2]]
                assert result.headers["content-disposition"].startswith("attachment;")
                rag = await client.get(f"{url}/files/{index}/rag")
                assert rag.status_code == 200 and '"page_number": 1' in rag.text
            reviews = (await client.get("/api/review")).json()["documents"]
            assert len(reviews) == 2
            review = reviews[0]
            url = "/api/review/" + review["document_id"] + "/" + review["run_id"]
            assert (await client.post(url + "/final")).status_code == 409
            for number in (1, 2):
                target = url + f"/pages/{number}"
                page = (await client.get(target)).json()
                assert page["status"] == "pending"
                assert (await client.get(target + "/images/0")).headers[
                    "content-type"
                ] == "image/png"
                payload = {
                    "revision": page["revision"],
                    "text": f"# Düzeltilmiş\n\nSayfa {number}.",
                    "active_seconds": number if number == 1 else None,
                }
                assert (await client.put(target, json=payload)).status_code == 200
                assert (await client.put(target, json=payload)).status_code == 409
                saved = (await client.get(target)).json()["history"][0]
                assert saved["before_status"] == "pending"
                assert saved["after_text"] == payload["text"]
                assert saved["active_seconds"] == payload["active_seconds"]
            final = (await client.post(url + "/final")).json()
            assert final["revision"] == 2
            result = await client.get(url + "/final/2/markdown")
            assert "Düzeltilmiş" in result.text and "status=verified" in result.text
            result = await client.get(url + "/final/2/rag")
            import json

            chunks = [json.loads(line) for line in result.text.splitlines()]
            assert [chunk["page_number"] for chunk in chunks] == [1, 2]
            assert all(chunk["review_status"] == "verified" for chunk in chunks)

    asyncio.run(scenario())
    assert (
        len(calls) == 2
    )  # The second PDF has identical bytes and reuses both responses.

    async def open_saved_reviews():
        old = pdf.parent / "output"
        app = create_app(pdf.parent / "new-uploads", review_roots=(old, old))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            documents = (await client.get("/api/review")).json()["documents"]
            assert len(documents) == 2
            item = documents[0]
            detail = await client.get(
                f"/api/review/{item['document_id']}/{item['run_id']}"
            )
            assert detail.status_code == 200 and len(detail.json()["pages"]) == 2

    asyncio.run(open_saved_reviews())


def test_drive_job_produces_downloadable_markdown(monkeypatch, pdf):
    monkeypatch.setenv("NVIDIA_API_KEY", "fixture-server-key")
    monkeypatch.delenv("PDF2RAG_GOOGLE_CLIENT_ID", raising=False)

    def import_pdf(client, link, folder, maximum, token):
        assert (
            link.startswith("https://drive.google.com/file/d/")
            and token == "mock-token"
        )
        path = folder / "drive.pdf"
        path.write_bytes(pdf.read_bytes())
        return path, path.stat().st_size

    def parse(settings, key):
        assert key == "fixture-server-key"
        return NvidiaParseClient(
            settings,
            key,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={
                        "content": "<x_0><y_0>PDF body<x_1><y_1><class_Text>",
                        "finish_reason": "stop",
                        "usage": {"output_tokens": 20},
                    },
                )
            ),
        )

    monkeypatch.setattr("pdf2rag.web.download_pdf", import_pdf)
    monkeypatch.setattr("pdf2rag.web.NvidiaParseClient", parse)

    async def scenario():
        output = pdf.parent / "drive-output"
        transport = httpx.ASGITransport(app=create_app(output))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://localhost"
        ) as client:
            assert (await client.get("/api/settings")).json()["google_client_id"] == ""
            write_google_client(output, "1234-fixture.apps.googleusercontent.com")
            settings = (await client.get("/api/settings")).json()
            assert settings == {
                "nvidia_configured": True,
                "google_client_id": "1234-fixture.apps.googleusercontent.com",
            }
            body = {
                "links": ["https://drive.google.com/file/d/fixture1234/view"],
                "refine": False,
                "token": "mock-token",
            }
            assert (await client.post("/api/drive", json=body)).status_code == 403
            response = await client.post(
                "/api/drive", headers={"X-Pdf2RAG": "upload"}, json=body
            )
            assert response.status_code == 202, response.text
            url = "/api/jobs/" + response.json()["id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                job = (await client.get(url)).json()["files"][0]
                if job["state"] not in {"queued", "processing"}:
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("Drive job did not finish")
            assert "clean_markdown" in job["downloads"]
            assert {"preservation", "rag_json", "rag_markdown"} <= set(job["downloads"])
            assert "fixture-server-key" not in str(job) and "mock-token" not in str(job)
            download = await client.get(url + "/files/0/clean_markdown")
            assert download.text == "PDF body\n\nPDF body\n"
            rag = (await client.get(url + "/files/0/rag_json")).json()
            assert rag["pages"][0]["blocks"][0]["corrected_text"] == "PDF body"
            assert rag["pages"][0]["blocks"][0]["review_required"]
            preservation = (await client.get(url + "/files/0/preservation")).json()
            assert preservation["summary"]["blocks"] == 2
            review_url = (
                f"/api/review/{preservation['document_id']}/{preservation['run_id']}"
            )
            review = (await client.get(review_url)).json()
            assert set(review["verified_downloads"]) == {
                "preservation",
                "rag-json",
                "rag-markdown",
            }
            assert (
                await client.get(review_url + "/verified/preservation")
            ).json() == preservation
            assert (
                "Kaynak sayfa 1"
                in (await client.get(url + "/files/0/rag_markdown")).text
            )

    asyncio.run(scenario())
