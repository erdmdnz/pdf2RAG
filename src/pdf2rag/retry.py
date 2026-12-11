from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import uniform
from time import sleep

from pdf2rag.providers.nvidia_parse import ParseError, RawResponse

RETRYABLE = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 30.0


def retry_after(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        date = parsedate_to_datetime(value)
        return max(0, (date - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0


def request_with_retry(
    send: Callable[[], RawResponse],
    archive: Callable[[int, RawResponse], None],
    retries: int,
) -> RawResponse:
    for attempt in range(retries + 1):
        try:
            response = send()
        except ParseError as error:
            if attempt == retries or error.code not in {
                "network_timeout",
                "network_error",
            }:
                raise
            delay = 0.0
        else:
            archive(attempt, response)
            delay = retry_after(response.retry_after)
            if (
                attempt == retries
                or response.status_code not in RETRYABLE
                or delay > MAX_RETRY_WAIT
            ):
                return response
        sleep(max(delay, 0.5 * 2**attempt + uniform(0, 0.25)))
    raise AssertionError("retry loop must return or raise")
