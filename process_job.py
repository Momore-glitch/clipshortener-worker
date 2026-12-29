from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlparse

import requests


# ---------------------------------------------------------------------------
# Configuration and input validation
# ---------------------------------------------------------------------------

CONTROL_URL = os.environ["CONTROL_URL"].strip().rstrip("/")
WORKER_SECRET = os.environ["WORKER_SECRET"].strip()
B2_KEY_ID = os.environ["B2_KEY_ID"].strip()
B2_APPLICATION_KEY = os.environ["B2_APPLICATION_KEY"].strip()
B2_BUCKET = os.environ["B2_BUCKET"].strip()
B2_AUTH_URL = "https://api.backblazeb2.com/b2api/v4/b2_authorize_account"

JOB_ID = os.environ["JOB_ID"].strip()
_raw_payload = json.loads(os.environ["JOB_PAYLOAD"])
PAYLOAD = _raw_payload.get("job", _raw_payload) if isinstance(_raw_payload, dict) else {}

if not isinstance(PAYLOAD, dict):
    raise RuntimeError("The processor received an invalid job payload.")
if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", JOB_ID):
    raise RuntimeError("The processor received an invalid job identifier.")
if not CONTROL_URL or urlparse(CONTROL_URL).scheme != "https" or not urlparse(CONTROL_URL).netloc:
    raise RuntimeError("CONTROL_URL must be a valid HTTPS URL.")
if not all((WORKER_SECRET, B2_KEY_ID, B2_APPLICATION_KEY, B2_BUCKET)):
    raise RuntimeError("One or more required processor credentials are missing.")

ROOT = Path("/tmp/clipshortener-worker")
JOBDIR = ROOT / JOB_ID
JOBDIR.mkdir(parents=True, exist_ok=True)

# Never allow a job-supplied filename to escape its isolated working directory.
_raw_filename = str(PAYLOAD.get("filename") or "input.mp4")
_filename = Path(_raw_filename.replace("\\", "/")).name
_filename = re.sub(r"[^A-Za-z0-9._-]", "_", _filename).strip("._")
if not _filename:
    _filename = "input.mp4"
SOURCE = JOBDIR / _filename

UPLOAD_BLOCK_SIZE = 16 * 1024 * 1024
SOURCE_RANGE_SIZE = 64 * 1024 * 1024
SOURCE_RANGE_ATTEMPTS = 5
SOURCE_RANGE_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}

# These limits apply to one GitHub Actions job, not to all concurrent workflow
# runs. Keep defaults conservative so several independent jobs do not each
# create large numbers of simultaneous storage connections.
SOURCE_RANGE_CONCURRENCY = max(
    1,
    min(4, int(os.getenv("CLIPSHORTENER_SOURCE_RANGE_CONCURRENCY", "2"))),
)
SOURCE_STREAM_BLOCK_SIZE = 8 * 1024 * 1024
OUTPUT_UPLOAD_CONCURRENCY = max(
    1,
    min(4, int(os.getenv("CLIPSHORTENER_OUTPUT_UPLOAD_CONCURRENCY", "2"))),
)

STATUS_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}
B2_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}


class RetryableRangeStatus(RuntimeError):
    """A source-range HTTP response that is safe to retry."""


class RetryableB2Response(RuntimeError):
    """A transient B2 API response that is safe to retry."""


def _retry_delay(attempt: int, cap: int = 16) -> int:
    return min(2 ** max(0, attempt - 1), cap)


def _build_ranges(total_size: int, range_size: int = SOURCE_RANGE_SIZE) -> list[tuple[int, int]]:
    """Return inclusive, non-overlapping ranges covering a file exactly once."""
    if total_size <= 0:
        raise ValueError("total_size must be positive")
    if range_size <= 0:
        raise ValueError("range_size must be positive")
    return [
        (start, min(start + range_size, total_size) - 1)
        for start in range(0, total_size, range_size)
    ]


def _response_error(response: requests.Response, label: str) -> RuntimeError:
    return RuntimeError(
        f"{label}: HTTP {response.status_code}; "
        f"response={response.text[:500]}"
    )


# ---------------------------------------------------------------------------
# Backblaze B2 authentication and status reporting
# ---------------------------------------------------------------------------


def auth():
    """Authorize against B2, retrying transient service failures."""
    last_error = None
    for attempt in range(1, 6):
        try:
            response = requests.get(
                B2_AUTH_URL,
                auth=(B2_KEY_ID, B2_APPLICATION_KEY),
                headers={"User-Agent": "ClipShortener-Processor/5.0"},
                timeout=(15, 45),
            )
            if response.status_code in B2_RETRYABLE_STATUSES:
                last_error = _response_error(response, "B2 authorization failed")
                response.close()
            else:
                response.raise_for_status()
                data = response.json()
                storage = data["apiInfo"]["storageApi"]
                allowed = storage.get("allowed", {}).get("buckets", [])
                bucket = next((b for b in allowed if b.get("name") == B2_BUCKET), None)
                if not bucket:
                    raise RuntimeError(
                        f"B2 bucket {B2_BUCKET!r} is not allowed to this application key"
                    )
                return (
                    data["authorizationToken"],
                    storage["apiUrl"],
                    storage["downloadUrl"],
                    bucket["id"],
                )
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            if response is not None and response.status_code not in B2_RETRYABLE_STATUSES:
                raise RuntimeError(
                    f"B2 authorization rejected the configured credentials (HTTP {response.status_code})."
                ) from exc
            last_error = exc
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("B2 returned an invalid authorization response.") from exc

        if attempt < 5:
            delay = _retry_delay(attempt, 8)
            print(
                f"B2_AUTH_RETRY attempt={attempt}/5 retry_in={delay}s "
                f"error={str(last_error)[:300]}",
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError(f"B2 authorization failed after 5 attempts: {last_error}") from last_error


def status(state, progress=None, message=None, clips=None):
    """Report worker progress, retrying transient failures without hiding final failures."""
    data = {"status": state}
    if progress is not None:
        data["progress"] = progress
    if message is not None:
        data["message"] = message
    if clips is not None:
        data["clips"] = clips

    url = f"{CONTROL_URL}/api/jobs/{quote(JOB_ID, safe='')}/worker-status"
    headers = {
        "X-Worker-Secret": WORKER_SECRET,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    max_attempts = 5
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=(15, 30))
            if response.status_code not in STATUS_RETRYABLE_STATUSES:
                response.raise_for_status()
                return
            last_error = _response_error(response, "Worker status update failed")
            response.close()
        except requests.RequestException as exc:
            last_error = exc
            response = getattr(exc, "response", None)
            if response is not None and response.status_code not in STATUS_RETRYABLE_STATUSES:
                raise

        if attempt < max_attempts:
            delay = _retry_delay(attempt, 8)
            print(
                f"WORKER_STATUS_RETRY attempt={attempt}/{max_attempts} "
                f"state={state} retry_in={delay}s error={str(last_error)[:250]}",
                flush=True,
            )
            time.sleep(delay)

    if state not in {"complete", "error"}:
        print(
            f"WORKER_STATUS_WARNING state={state} "
            f"error={str(last_error)[:500]}; continuing processing",
            flush=True,
        )
        return

    raise RuntimeError(
        f"Final worker status '{state}' failed after {max_attempts} attempts: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# Verified, bounded parallel source acquisition
# ---------------------------------------------------------------------------


def download_source():
    """Download the private source in verified byte ranges with bounded concurrency.

    Each worker writes to a disjoint part of a pre-sized temporary file using
    its own file handle. A failed range is restarted at its own offset. A source
    file is promoted to its final name only after all ranges and the final size
    have been verified.
    """
    url = f"{CONTROL_URL}/api/jobs/{quote(JOB_ID, safe='')}/source"
    headers = {
        "X-Worker-Secret": WORKER_SECRET,
        "Accept": "application/octet-stream",
        "Accept-Encoding": "identity",
    }
    temp = SOURCE.with_suffix(SOURCE.suffix + ".part")

    expected_size = int(PAYLOAD.get("total_size") or 0)
    if expected_size <= 0:
        try:
            head = requests.head(
                url,
                headers=headers,
                timeout=(15, 60),
                allow_redirects=False,
            )
            head.raise_for_status()
            expected_size = int(head.headers.get("Content-Length") or 0)
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                "Could not determine source size from the Cloudflare source proxy."
            ) from exc
        finally:
            if "head" in locals():
                head.close()

    if expected_size <= 0:
        raise RuntimeError("The source payload did not contain a valid video size.")

    ranges = _build_ranges(expected_size, SOURCE_RANGE_SIZE)
    sessions: list[requests.Session] = []
    sessions_lock = threading.Lock()
    session_local = threading.local()

    def get_session() -> requests.Session:
        session = getattr(session_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": "ClipShortener-Processor/5.0"})
            session_local.session = session
            with sessions_lock:
                sessions.append(session)
        return session

    def download_range(offset: int, end: int) -> tuple[int, float]:
        expected_range_bytes = end - offset + 1
        range_headers = {**headers, "Range": f"bytes={offset}-{end}"}
        range_started = time.monotonic()
        last_error = None

        for attempt in range(1, SOURCE_RANGE_ATTEMPTS + 1):
            received = 0
            try:
                with get_session().get(
                    url,
                    headers=range_headers,
                    stream=True,
                    timeout=(30, 180),
                ) as response:
                    if response.status_code != 206:
                        if response.status_code in SOURCE_RANGE_RETRYABLE_STATUSES:
                            raise RetryableRangeStatus(
                                f"Retryable source range HTTP {response.status_code}"
                            )
                        raise RuntimeError(
                            f"Cloudflare source range {offset}-{end} expected HTTP 206 "
                            f"but received HTTP {response.status_code}."
                        )

                    expected_content_range = f"bytes {offset}-{end}/{expected_size}"
                    content_range = response.headers.get("Content-Range", "").strip()
                    if content_range != expected_content_range:
                        raise RuntimeError(
                            "Cloudflare returned an incorrect Content-Range: "
                            f"expected={expected_content_range!r} "
                            f"received={content_range!r}"
                        )

                    declared_length = response.headers.get("Content-Length")
                    if declared_length:
                        try:
                            declared_length_value = int(declared_length)
                        except ValueError as exc:
                            raise RuntimeError(
                                "Cloudflare source range returned an invalid "
                                f"Content-Length: {declared_length!r}"
                            ) from exc
                        if declared_length_value != expected_range_bytes:
                            raise RuntimeError(
                                "Cloudflare source range length mismatch: "
                                f"expected={expected_range_bytes} "
                                f"declared={declared_length_value}"
                            )

                    # Every concurrent request has its own descriptor and seeks
                    # only within its exclusive byte interval.
                    with temp.open("r+b") as output:
                        output.seek(offset)
                        for block in response.iter_content(chunk_size=SOURCE_STREAM_BLOCK_SIZE):
                            if not block:
                                continue
                            received += len(block)
                            if received > expected_range_bytes:
                                raise RuntimeError(
                                    f"Cloudflare sent too many bytes for range {offset}-{end}."
                                )
                            output.write(block)
                        output.flush()

                if received != expected_range_bytes:
                    raise requests.exceptions.ChunkedEncodingError(
                        f"Incomplete source range: expected={expected_range_bytes} received={received}"
                    )

                elapsed = time.monotonic() - range_started
                print(
                    f"SOURCE_RANGE_OK start={offset} end={end} bytes={received} "
                    f"seconds={elapsed:.2f}",
                    flush=True,
                )
                return received, elapsed

            except RetryableRangeStatus as exc:
                last_error = exc
            except requests.RequestException as exc:
                last_error = exc
            except RuntimeError:
                # Invalid ranges, unexpected status codes and mismatched byte
                # metadata are permanent failures; do not conceal them with retries.
                raise

            if attempt < SOURCE_RANGE_ATTEMPTS:
                delay = _retry_delay(attempt)
                print(
                    f"SOURCE_RANGE_RETRY range={offset}-{end} "
                    f"attempt={attempt}/{SOURCE_RANGE_ATTEMPTS} retry_in={delay}s "
                    f"error={str(last_error)[:300]}",
                    flush=True,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Source range {offset}-{end} failed after {SOURCE_RANGE_ATTEMPTS} attempts: "
            f"{last_error}"
        ) from last_error

    temp.unlink(missing_ok=True)
    started_at = time.monotonic()
    completed_bytes = 0
    last_status_bucket = 0
    max_workers = min(SOURCE_RANGE_CONCURRENCY, len(ranges))

    try:
        with temp.open("w+b") as output:
            output.truncate(expected_size)

        print(
            f"SOURCE_RANGE_PLAN bytes={expected_size} ranges={len(ranges)} "
            f"range_size={SOURCE_RANGE_SIZE} concurrency={max_workers} "
            f"scope=single_workflow_job",
            flush=True,
        )

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="source-range",
        ) as pool:
            futures = {
                pool.submit(download_range, offset, end): (offset, end)
                for offset, end in ranges
            }
            try:
                for future in as_completed(futures):
                    offset, end = futures[future]
                    received, elapsed = future.result()
                    completed_bytes += received
                    percent = completed_bytes * 100.0 / expected_size
                    print(
                        f"SOURCE_RANGE_PROGRESS completed={completed_bytes} "
                        f"total={expected_size} progress={percent:.1f}% "
                        f"last_range={offset}-{end} last_seconds={elapsed:.2f}",
                        flush=True,
                    )

                    status_bucket = completed_bytes // (512 * 1024 * 1024)
                    if status_bucket > last_status_bucket:
                        last_status_bucket = status_bucket
                        status(
                            "processing",
                            5,
                            f"Downloading source through Cloudflare... {int(percent)}%",
                        )
            except Exception:
                for future in futures:
                    future.cancel()
                raise

        if completed_bytes != expected_size:
            raise RuntimeError(
                f"Parallel source download size mismatch: expected={expected_size} "
                f"completed={completed_bytes}"
            )

        with temp.open("r+b") as output:
            output.flush()
            os.fsync(output.fileno())

        actual_size = temp.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Source proxy download size mismatch: expected={expected_size} received={actual_size}"
            )

        temp.replace(SOURCE)
        print(
            f"SOURCE_PROXY_DOWNLOAD_OK bytes={actual_size} expected_bytes={expected_size} "
            f"range_size={SOURCE_RANGE_SIZE} concurrency={max_workers} "
            f"seconds={time.monotonic() - started_at:.2f}",
            flush=True,
        )
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    finally:
        # Close each thread-confined requests.Session once all range workers
        # have exited. This releases its connection pool and sockets.
        for session in sessions:
            session.close()


# ---------------------------------------------------------------------------
# Verified, bounded output uploads
# ---------------------------------------------------------------------------


def b2_upload_file(path: Path, key: str, content_type: str):
    """Upload a non-empty output to B2 with one local SHA-1 calculation."""
    size = path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Refusing to upload empty file: {path.name}")

    upload_started = time.monotonic()
    digest = hashlib.sha1()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(UPLOAD_BLOCK_SIZE), b""):
            digest.update(block)
    expected_sha1 = digest.hexdigest().lower()

    last_error = None
    for attempt in range(1, 5):
        try:
            token, api_url, _, bucket_id = auth()
            upload_info_response = requests.get(
                f"{api_url}/b2api/v4/b2_get_upload_url",
                params={"bucketId": bucket_id},
                headers={"Authorization": token},
                timeout=(15, 45),
            )
            if upload_info_response.status_code in B2_RETRYABLE_STATUSES:
                last_error = _response_error(
                    upload_info_response,
                    "B2 upload URL request failed",
                )
                upload_info_response.close()
                raise RetryableB2Response(str(last_error))
            upload_info_response.raise_for_status()
            info = upload_info_response.json()
            upload_info_response.close()

            with path.open("rb") as source:
                with requests.post(
                    info["uploadUrl"],
                    headers={
                        "Authorization": info["authorizationToken"],
                        "X-Bz-File-Name": quote(key, safe=""),
                        "Content-Type": content_type,
                        "Content-Length": str(size),
                        "X-Bz-Content-Sha1": expected_sha1,
                    },
                    data=source,
                    timeout=(30, 1800),
                ) as response:
                    if response.ok:
                        result = response.json()
                        remote_sha1 = str(
                            result.get("contentSha1")
                            or result.get("content_sha1")
                            or ""
                        ).lower()

                        if remote_sha1 and remote_sha1 != expected_sha1:
                            raise RuntimeError(
                                f"B2 checksum mismatch for {path.name}: "
                                f"expected={expected_sha1} remote={remote_sha1}"
                            )

                        elapsed = time.monotonic() - upload_started
                        print(
                            f"B2_OUTPUT_UPLOAD_OK file={path.name} bytes={size} "
                            f"seconds={elapsed:.2f} "
                            f"sha1_verified={remote_sha1 == expected_sha1}",
                            flush=True,
                        )
                        return result

                    if response.status_code in B2_RETRYABLE_STATUSES or response.status_code == 401:
                        last_error = _response_error(response, "B2 output upload failed")
                    else:
                        raise _response_error(response, "B2 output upload failed")

        except (requests.RequestException, RetryableB2Response) as exc:
            last_error = exc
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("B2 returned an invalid upload response.") from exc

        if attempt < 4:
            delay = _retry_delay(attempt, 8)
            print(
                f"B2_OUTPUT_RETRY file={path.name} attempt={attempt}/4 "
                f"retry_in={delay}s error={str(last_error)[:300]}",
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError(
        f"B2 output upload failed after 4 attempts for {path.name}: {last_error}"
    ) from last_error


def upload_one(path: Path, job_dir: Path):
    """Probe before upload so invalid output metadata cannot strand an uploaded clip."""
    import app

    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"Output clip is missing or empty: {path.name}")

    info = app.probe(path)
    duration = float(info.get("duration") or 0)
    if duration <= 0:
        raise RuntimeError(f"Output clip has an invalid duration: {path.name}")

    key = f"jobs/{JOB_ID}/clips/{path.name}"
    b2_upload_file(path, key, "video/mp4")

    vtt_path = job_dir / f"{path.stem}.vtt"
    return {
        "name": path.name,
        "duration": round(duration, 2),
        "size": path.stat().st_size,
        "url": f"{CONTROL_URL}/api/jobs/{JOB_ID}/download/{path.name}",
        # The existing API exposes /media/{name} for inline playback and byte
        # ranges. Do not emit the non-existent /preview/{name} route.
        "preview_url": f"{CONTROL_URL}/api/jobs/{JOB_ID}/media/{path.name}",
        "vtt": (
            f"{CONTROL_URL}/api/jobs/{JOB_ID}/captions/{vtt_path.name}"
            if vtt_path.is_file()
            else ""
        ),
        "has_vtt": vtt_path.is_file(),
    }


def upload_outputs():
    """Upload clips and captions through one bounded pool for this workflow job."""
    import app

    job_dir = Path(app.JOBS_ROOT) / JOB_ID
    outdir = job_dir / "clips"
    clips = sorted(path for path in outdir.glob("clip_*.mp4") if path.is_file())
    vtts = sorted(path for path in job_dir.glob("*.vtt") if path.is_file())

    if not clips:
        raise RuntimeError("No clips were available for output upload.")

    def upload_vtt(path: Path):
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Caption file is missing or empty: {path.name}")
        b2_upload_file(
            path,
            f"jobs/{JOB_ID}/captions/{path.name}",
            "text/vtt; charset=utf-8",
        )

    tasks = [("clip", path) for path in clips]
    tasks.extend(("caption", path) for path in vtts)
    output_workers = min(OUTPUT_UPLOAD_CONCURRENCY, len(tasks))
    results = []

    with ThreadPoolExecutor(
        max_workers=max(1, output_workers),
        thread_name_prefix="output-upload",
    ) as pool:
        futures = {
            (
                pool.submit(upload_one, path, job_dir)
                if kind == "clip"
                else pool.submit(upload_vtt, path)
            ): (kind, path)
            for kind, path in tasks
        }
        try:
            for future in as_completed(futures):
                kind, path = futures[future]
                value = future.result()
                if kind == "clip":
                    results.append(value)
        except Exception:
            for future in futures:
                future.cancel()
            raise

    results.sort(key=lambda item: item["name"])
    print(
        f"OUTPUT_UPLOAD_CONCURRENCY clips={len(clips)} captions={len(vtts)} "
        f"workers={output_workers} scope=single_workflow_job",
        flush=True,
    )
    return results


# ---------------------------------------------------------------------------
# End-to-end processing
# ---------------------------------------------------------------------------


def main():
    job_started = time.monotonic()

    status("processing", 1, "Processing worker started.")
    status("processing", 5, "Downloading source through Cloudflare...")

    download_started = time.monotonic()
    download_source()
    download_seconds = time.monotonic() - download_started

    source_size = SOURCE.stat().st_size
    print(
        f"PHASE_DOWNLOAD seconds={download_seconds:.2f} bytes={source_size}",
        flush=True,
    )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import app

    info = app.probe(SOURCE)
    print(
        "SOURCE_PROFILE "
        f"bytes={source_size} duration={info['duration']:.3f} "
        f"width={info['width']} height={info['height']} "
        f"avg_fps={info['avg_frame_rate']} r_fps={info['r_frame_rate']}",
        flush=True,
    )

    status("processing", 16, "Creating clips...")

    encode_started = time.monotonic()
    clips = app.create_clips(
        JOB_ID,
        SOURCE,
        float(PAYLOAD.get("clip_length", 30)),
        PAYLOAD.get("export_format", "original:source"),
        float(PAYLOAD.get("start", 0)),
        PAYLOAD.get("end"),
        PAYLOAD.get("captions"),
        info=info,
    )
    encode_seconds = time.monotonic() - encode_started

    if not clips:
        raise RuntimeError("No clips were produced.")

    missing = [str(path) for path in clips if not Path(path).is_file() or Path(path).stat().st_size <= 0]
    if missing:
        raise RuntimeError(
            "One or more generated clips are missing or empty: " + ", ".join(missing[:5])
        )

    output_bytes = sum(Path(path).stat().st_size for path in clips)
    print(
        f"PHASE_CLIP_PROCESS seconds={encode_seconds:.2f} "
        f"clips={len(clips)} output_bytes={output_bytes}",
        flush=True,
    )

    status("processing", 80, f"Uploading {len(clips)} finished clips...")

    upload_started = time.monotonic()
    result = upload_outputs()
    upload_seconds = time.monotonic() - upload_started

    uploaded_bytes = sum(int(item.get("size") or 0) for item in result)
    print(
        f"PHASE_OUTPUT_UPLOAD seconds={upload_seconds:.2f} "
        f"clips={len(result)} output_bytes={uploaded_bytes}",
        flush=True,
    )

    if len(result) != len(clips):
        raise RuntimeError(
            f"Output upload count mismatch: created={len(clips)} uploaded={len(result)}"
        )

    status("complete", 100, "Your clips are ready.", result)

    total_seconds = time.monotonic() - job_started
    print(
        f"PHASE_JOB_TOTAL seconds={total_seconds:.2f} "
        f"download_seconds={download_seconds:.2f} "
        f"encode_seconds={encode_seconds:.2f} "
        f"output_upload_seconds={upload_seconds:.2f} "
        f"input_bytes={source_size} output_bytes={uploaded_bytes} "
        f"clips={len(result)}",
        flush=True,
    )

    SOURCE.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"WORKER FAILED: {exc}", file=sys.stderr)
        try:
            status("error", 0, str(exc)[:700])
        except Exception as status_exc:
            print(
                f"WORKER_ERROR_STATUS_FAILED: {status_exc}",
                file=sys.stderr,
            )
        raise
