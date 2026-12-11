"""Stream PDF blobs from explicit Google Drive file links."""

import re
from email.message import Message
from pathlib import Path, PureWindowsPath
from urllib.parse import parse_qs, urlsplit

import httpx

FILE_ID = re.compile(r"[A-Za-z0-9_-]{8,160}")
FILE_PATH = re.compile(r"/file/d/([A-Za-z0-9_-]+)/?(?:view|preview|edit)?/?")
DRIVE_FILES = "https://www.googleapis.com/drive/v3/files"


def list_pdfs(client: httpx.Client, token: str, page: str | None = None) -> dict:
    params = {
        "q": "trashed = false and mimeType = 'application/pdf'",
        "fields": "nextPageToken,files(id,name,resourceKey)",
        "pageSize": "50",
        "orderBy": "modifiedTime desc",
    }
    if page:
        params["pageToken"] = page
    try:
        reply = client.get(
            DRIVE_FILES,
            params=params,
            headers={"Authorization": f"Bearer {token}"},
            follow_redirects=False,
        )
        if reply.status_code == 401:
            raise ValueError("Google oturumu sona erdi. Drive’ı yeniden bağlayın.")
        if reply.status_code != 200:
            raise ValueError(
                "Drive dosyaları listelenemedi. Okuma iznini kontrol edin."
            )
        data = reply.json()
        return {
            "files": data.get("files", []),
            "nextPageToken": data.get("nextPageToken"),
        }
    except (httpx.RequestError, AttributeError):
        raise ValueError("Google Drive bağlantısı tamamlanamadı.") from None


def drive_reference(link: str) -> tuple[str, str | None]:
    try:
        url = urlsplit(link.strip())
        query = parse_qs(url.query)
        match = FILE_PATH.fullmatch(url.path)
        file_id = (
            match[1]
            if match
            else query.get("id", [""])[0]
            if url.path in {"/open", "/uc"}
            else ""
        )
        resource_key = query.get("resourcekey", [None])[0]
        if (
            url.scheme == "https"
            and url.netloc == "drive.google.com"
            and FILE_ID.fullmatch(file_id)
            and (resource_key is None or FILE_ID.fullmatch(resource_key))
        ):
            return file_id, resource_key
    except ValueError:
        pass
    raise ValueError("Geçerli bir Google Drive PDF dosyası bağlantısı girin.")


def download_pdf(
    client: httpx.Client, link: str, folder: Path, maximum: int, token: str | None
) -> tuple[Path, int]:
    file_id, resource_key = drive_reference(link)
    if token:
        url = f"{DRIVE_FILES}/{file_id}"
        params = {"alt": "media", "supportsAllDrives": "true"}
        headers = {"Authorization": f"Bearer {token}"}
        if resource_key:
            headers["X-Goog-Drive-Resource-Keys"] = f"{file_id}/{resource_key}"
    else:
        url = "https://drive.usercontent.google.com/download"
        params = {"id": file_id, "export": "download", "confirm": "t"}
        headers = {}
        if resource_key:
            params["resourcekey"] = resource_key
    try:
        drive_name = None
        if token:
            metadata = client.get(
                url,
                params={"fields": "name,mimeType", "supportsAllDrives": "true"},
                headers=headers,
                follow_redirects=False,
            )
            if metadata.status_code == 401:
                raise ValueError("Google oturumu sona erdi. Drive’ı yeniden bağlayın.")
            if metadata.status_code != 200:
                raise ValueError(
                    "Drive dosyasına erişilemedi. Bağlantıyı ve erişim iznini kontrol edin."
                )
            details = metadata.json()
            if (
                not isinstance(details, dict)
                or details.get("mimeType") != "application/pdf"
            ):
                raise ValueError("Seçilen Drive dosyası PDF değil.")
            drive_name = details.get("name")
        with client.stream(
            "GET", url, params=params, headers=headers, follow_redirects=False
        ) as reply:
            if reply.status_code != 200:
                raise ValueError(
                    "Drive dosyasına erişilemedi. Bağlantıyı ve erişim iznini kontrol edin."
                )
            size = reply.headers.get("content-length", "")
            if size.isdecimal() and int(size) > maximum:
                raise ValueError("Drive dosyaları için toplam 4 GiB sınırı aşıldı.")
            disposition = Message()
            disposition["Content-Disposition"] = reply.headers.get(
                "content-disposition", ""
            )
            name = drive_name or disposition.get_filename() or f"drive-{file_id}.pdf"
            name = re.sub(r"[^\w .()-]", "_", name, flags=re.UNICODE).strip(". ")
            if name and not name.lower().endswith(".pdf"):
                name += ".pdf"
            if not name or len(name) > 180 or PureWindowsPath(name).is_reserved():
                name = f"drive-{file_id}.pdf"
            chunks = reply.iter_bytes(chunk_size=65536)
            first = next(chunks, b"")
            if b"%PDF-" not in first[:1024] or reply.headers.get(
                "content-type", ""
            ).lower().startswith("text/html"):
                raise ValueError(
                    "Drive PDF döndürmedi. Özel dosyalar için bir Google erişim belirteci girin."
                )
            path = folder / name
            received = len(first)
            if received > maximum:
                raise ValueError("Drive dosyaları için toplam 4 GiB sınırı aşıldı.")
            with path.open("xb") as stream:
                stream.write(first)
                for chunk in chunks:
                    received += len(chunk)
                    if received > maximum:
                        raise ValueError(
                            "Drive dosyaları için toplam 4 GiB sınırı aşıldı."
                        )
                    stream.write(chunk)
            return path, received
    except httpx.RequestError:
        raise ValueError("Google Drive bağlantısı tamamlanamadı.") from None
