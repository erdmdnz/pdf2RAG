from pathlib import Path

from pydantic import BaseModel, ValidationError

from pdf2rag.ingestion import sha256
from pdf2rag.providers.nvidia_parse import ParseError, RawResponse
from pdf2rag.storage import write_json


class Checkpoint(BaseModel):
    version: int = 1
    key: str
    response_sha256: str
    body_hex: str
    status_code: int = 200

    @classmethod
    def load(cls, path: Path, key: str) -> RawResponse | None:
        try:
            saved = cls.model_validate_json(path.read_bytes())
            if (
                saved.version != 1
                or saved.key != key
                or saved.status_code not in {200, 413}
            ):
                return None
            body = bytes.fromhex(saved.body_hex)
            if sha256(body) != saved.response_sha256:
                return None
            response = RawResponse(body, saved.status_code)
            if response.status_code == 200:
                response.prediction()
        except (OSError, ValueError, ValidationError, ParseError):
            return None
        return response

    @classmethod
    def save(cls, path: Path, key: str, response: RawResponse) -> None:
        write_json(
            path,
            cls(
                key=key,
                response_sha256=sha256(response.body),
                body_hex=response.body.hex(),
                status_code=response.status_code,
            ),
        )
