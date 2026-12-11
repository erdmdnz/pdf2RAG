import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, model: BaseModel) -> None:
    atomic_write(path, (model.model_dump_json(indent=2) + "\n").encode("utf-8"))


def page_name(number: int) -> str:
    return f"page_{number:04d}"
