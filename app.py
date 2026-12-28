#!/usr/bin/env python3
"""Apply the MicMoment 2026-12-28 processor reliability patch.

Run from the processor repository root:
    python processor-patch/apply_processor_patch.py .

This creates timestamped backups before modifying process_job.py, app.py and
.github/workflows/process.yml. The patch is deliberately exact-match guarded:
it stops instead of silently applying to an unfamiliar source version.
"""
from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


DOWNLOAD_FUNCTION = r'''def download_source():
    """Download the private source using verified, bounded parallel byte ranges.

    Each request writes to a disjoint region of a pre-sized temporary file using
    its own file handle. A failed range is overwritten from its start on retry;
    other completed ranges remain intact. Parallelism is deliberately capped so
    one large job cannot open an unbounded number of storage connections.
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
                timeout=(30, 60),
                allow_redirects=False,
            )
            head.raise_for_status()
            expected_size = int(head.headers.get("Content-Length") or 0)
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(
                "Could not determine source size from the Cloudflare source proxy."
            ) from exc

    if expected_size <= 0:
        raise RuntimeError("The source payload did not contain a valid video size.")

    ranges = [
        (offset, min(offset + SOURCE_RANGE_SIZE, expected_size) - 1)
        for offset in range(0, expected_size, SOURCE_RANGE_SIZE)
    ]
    if not ranges:
        raise RuntimeError("The source payload did not contain any downloadable ranges.")

    # Use a small thread-local requests connection pool so each download
    # worker can reuse its keep-alive connection across multiple ranges.
    session_local = threading.local()

    def get_session():
        session = getattr(session_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": "MicMoment-Processor/5.0"})
            session_local.session = session
        return session

    def download_range(offset: int, end: int) -> tuple[int, float]:
        expected_range_bytes = end - offset + 1
        range_headers = {
            **headers,
            "Range": f"bytes={offset}-{end}",
        }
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
                        # Never read a 200 response body here: it could be the
                        # entire multi-gigabyte source if Range was ignored.
                        if response.status_code in SOURCE_RANGE_RETRYABLE_STATUSES:
                            raise requests.HTTPError(
                                f"Retryable source range HTTP {response.status_code}",
                                response=response,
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
                            declared_length = int(declared_length)
                        except ValueError as exc:
                            raise RuntimeError(
                                "Cloudflare source range returned an invalid "
                                f"Content-Length: {declared_length!r}"
                            ) from exc
                        if declared_length != expected_range_bytes:
                            raise RuntimeError(
                                "Cloudflare source range length mismatch: "
                                f"expected={expected_range_bytes} "
                                f"declared={declared_length}"
                            )

                    # Important: each worker owns its own descriptor. Do not
                    # share a seekable file object between download threads.
                    with temp.open("r+b") as output:
                        output.seek(offset)
                        for block in response.iter_content(
                            chunk_size=SOURCE_STREAM_BLOCK_SIZE
                        ):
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
                        "Incomplete source range: "
                        f"expected={expected_range_bytes} received={received}"
                    )

                elapsed = time.monotonic() - range_started
                print(
                    f"SOURCE_RANGE_OK start={offset} end={end} bytes={received} "
                    f"seconds={elapsed:.2f}",
                    flush=True,
                )
                return received, elapsed

            except requests.RequestException as exc:
                last_error = exc
            except RuntimeError as exc:
                last_error = exc
                if "Retryable source range HTTP" not in str(exc):
                    raise

            if attempt < SOURCE_RANGE_ATTEMPTS:
                delay = min(2 ** (attempt - 1), 16)
                print(
                    f"SOURCE_RANGE_RETRY range={offset}-{end} "
                    f"attempt={attempt}/{SOURCE_RANGE_ATTEMPTS} "
                    f"retry_in={delay}s error={str(last_error)[:300]}",
                    flush=True,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Source range {offset}-{end} failed after "
            f"{SOURCE_RANGE_ATTEMPTS} attempts: {last_error}"
        ) from last_error

    temp.unlink(missing_ok=True)
    started_at = time.monotonic()
    completed_bytes = 0
    last_status_bucket = 0
    max_workers = min(SOURCE_RANGE_CONCURRENCY, len(ranges))

    try:
        # Pre-size the temporary file. The independent workers then write
        # disjoint byte ranges without racing on a shared file cursor.
        with temp.open("w+b") as output:
            output.truncate(expected_size)

        print(
            f"SOURCE_RANGE_PLAN bytes={expected_size} ranges={len(ranges)} "
            f"range_size={SOURCE_RANGE_SIZE} concurrency={max_workers}",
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
                            f"Downloading source through Cloudflare... "
                            f"{int(percent)}%",
                        )
            except Exception:
                for future in futures:
                    future.cancel()
                raise

        if completed_bytes != expected_size:
            raise RuntimeError(
                f"Parallel source download size mismatch: "
                f"expected={expected_size} completed={completed_bytes}"
            )

        with temp.open("r+b") as output:
            output.flush()
            os.fsync(output.fileno())

        actual_size = temp.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Source proxy download size mismatch: "
                f"expected={expected_size} received={actual_size}"
            )

        temp.replace(SOURCE)
        print(
            f"SOURCE_PROXY_DOWNLOAD_OK bytes={actual_size} "
            f"expected_bytes={expected_size} range_size={SOURCE_RANGE_SIZE} "
            f"concurrency={max_workers} "
            f"seconds={time.monotonic() - started_at:.2f}",
            flush=True,
        )
    except Exception:
        temp.unlink(missing_ok=True)
        raise


'''

B2_UPLOAD_FUNCTION = r'''def b2_upload_file(path: Path, key: str, content_type: str):
    """Upload a file to B2 with explicit length and SHA-1 verification."""
    size = path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Refusing to upload empty file: {path.name}")

    upload_started = time.monotonic()

    # Hash the file once. The previous retry loop recalculated the checksum
    # after every transient B2 error, needlessly rereading large output files.
    digest = hashlib.sha1()
    with path.open("rb") as source:
        for block in iter(
            lambda: source.read(UPLOAD_BLOCK_SIZE),
            b"",
        ):
            digest.update(block)
    expected_sha1 = digest.hexdigest().lower()

    for attempt in range(1, 5):
        token, api_url, _, bucket_id = auth()
        upload_info_response = requests.get(
            f"{api_url}/b2api/v4/b2_get_upload_url",
            params={"bucketId": bucket_id},
            headers={"Authorization": token},
            timeout=30,
        )
        if upload_info_response.status_code == 401 and attempt < 4:
            continue
        upload_info_response.raise_for_status()
        info = upload_info_response.json()

        try:
            with path.open("rb") as source:
                response = requests.post(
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
                )
        except requests.RequestException:
            if attempt < 4:
                time.sleep(min(attempt, 3))
                continue
            raise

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

        if response.status_code in (401,) or response.status_code >= 500:
            if attempt < 4:
                time.sleep(min(attempt, 3))
                continue

        raise RuntimeError(
            f"B2 output upload failed: HTTP {response.status_code}; "
            f"content_type={response.headers.get('Content-Type', '')}; "
            f"response={response.text[:1000]}"
        )

    raise RuntimeError(f"B2 output upload failed after retries: {key}")


'''


UPLOAD_OUTPUTS_FUNCTION = r'''def upload_outputs():
    import app

    job_dir = Path(app.JOBS_ROOT) / JOB_ID
    outdir = job_dir / "clips"
    clips = sorted(outdir.glob("clip_*.mp4"))
    vtts = sorted(job_dir.glob("*.vtt"))

    if not clips:
        raise RuntimeError("No clips were available for output upload.")

    def upload_vtt(path: Path):
        b2_upload_file(
            path,
            f"jobs/{JOB_ID}/captions/{path.name}",
            "text/vtt; charset=utf-8",
        )

    # Use one bounded pool for MP4s and caption sidecars. The old code could
    # open four clip uploads plus four caption uploads per job; across several
    # simultaneous jobs this multiplied into dozens of storage connections.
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
        for future in as_completed(futures):
            kind, path = futures[future]
            value = future.result()
            if kind == "clip":
                results.append(value)

    print(
        f"OUTPUT_UPLOAD_CONCURRENCY clips={len(clips)} captions={len(vtts)} "
        f"workers={output_workers}",
        flush=True,
    )

    results.sort(key=lambda item: item["name"])
    return results


'''


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label} anchor; found {count}. No files have been written yet.")
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", nargs="?", default=".", help="processor repository root")
    args = parser.parse_args()
    root = Path(args.repo).resolve()
    paths = {
        "process": root / "process_job.py",
        "app": root / "app.py",
        "workflow": root / ".github" / "workflows" / "process.yml",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit("Missing expected processor files:\n" + "\n".join(missing))

    process_text = paths["process"].read_text(encoding="utf-8")
    app_text = paths["app"].read_text(encoding="utf-8")
    workflow_text = paths["workflow"].read_text(encoding="utf-8")

    if "SOURCE_RANGE_CONCURRENCY" not in process_text:
        process_text = replace_once(
            process_text,
            'import sys\nimport time\n',
            'import sys\nimport threading\nimport time\n',
            "threading import",
        )
        process_text = replace_once(
            process_text,
            'SOURCE_RANGE_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}\n',
            'SOURCE_RANGE_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}\n'
            'SOURCE_RANGE_CONCURRENCY = max(1, min(4, int(os.getenv("CLIPSHORTENER_SOURCE_RANGE_CONCURRENCY", "3"))))\n'
            'SOURCE_STREAM_BLOCK_SIZE = 8 * 1024 * 1024\n'
            'OUTPUT_UPLOAD_CONCURRENCY = max(1, min(6, int(os.getenv("CLIPSHORTENER_OUTPUT_UPLOAD_CONCURRENCY", "4"))))\n',
            "source/output concurrency settings",
        )
        start = process_text.find("def download_source():\n")
        end = process_text.find("def b2_upload_file(", start)
        if start < 0 or end < 0:
            raise RuntimeError("Could not find the exact download_source() function boundaries.")
        process_text = process_text[:start] + DOWNLOAD_FUNCTION + process_text[end:]
        start = process_text.find("def b2_upload_file(")
        end = process_text.find("def upload_one(", start)
        if start < 0 or end < 0:
            raise RuntimeError("Could not find the exact b2_upload_file() function boundaries.")
        process_text = process_text[:start] + B2_UPLOAD_FUNCTION + process_text[end:]
        process_text = replace_once(
            process_text,
            '        "url": f"{CONTROL_URL}/api/jobs/{JOB_ID}/download/{path.name}",\n',
            '        "url": f"{CONTROL_URL}/api/jobs/{JOB_ID}/download/{path.name}",\n'
            '        "preview_url": f"{CONTROL_URL}/api/jobs/{JOB_ID}/preview/{path.name}",\n',
            "clip preview URL",
        )
        start = process_text.find("def upload_outputs():\n")
        end = process_text.find("def main():", start)
        if start < 0 or end < 0:
            raise RuntimeError("Could not find the exact upload_outputs() function boundaries.")
        process_text = process_text[:start] + UPLOAD_OUTPUTS_FUNCTION + process_text[end:]

    if "segment_format_options" not in app_text:
        old_muxer = '"-f", "segment", "-segment_time"'
        count = app_text.count(old_muxer)
        if count != 3:
            raise RuntimeError(f"Expected three segment muxer commands in app.py; found {count}.")
        app_text = app_text.replace(
            old_muxer,
            '"-f", "segment", "-segment_format", "mp4", "-segment_format_options", "movflags=+faststart", "-segment_time"',
        )
        single_anchor = (
            '        if FFMPEG_X264_PARAMS:\n'
            '            single_cmd += ["-x264-params", FFMPEG_X264_PARAMS]\n'
            '        single_cmd += [str(output)]\n'
        )
        single_replacement = (
            '        if FFMPEG_X264_PARAMS:\n'
            '            single_cmd += ["-x264-params", FFMPEG_X264_PARAMS]\n'
            '        single_cmd += ["-movflags", "+faststart"]\n'
            '        single_cmd += [str(output)]\n'
        )
        app_text = replace_once(app_text, single_anchor, single_replacement, "single-file faststart option")

    if "micmoment-${{ github.event.client_payload.job.id" not in workflow_text:
        workflow_text = replace_once(
            workflow_text,
            "  process:\n",
            "  process:\n"
            "    # Distinct job IDs stay parallel; duplicate dispatches for the same\n"
            "    # job share a group and cannot consume two runners at once.\n"
            "    concurrency:\n"
            "      group: micmoment-${{ github.event.client_payload.job.id || github.run_id }}\n"
            "      cancel-in-progress: false\n",
            "per-job workflow concurrency",
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for key, text in (("process", process_text), ("app", app_text), ("workflow", workflow_text)):
        path = paths[key]
        backup = path.with_name(path.name + f".bak-{stamp}")
        shutil.copy2(path, backup)
        path.write_text(text, encoding="utf-8")
        print(f"UPDATED {path.relative_to(root)}")
        print(f"BACKUP  {backup.relative_to(root)}")
    print("PATCH_STATUS=SUCCESS")
    print("SOURCE_RANGE_CONCURRENCY=3 (configurable from 1 to 4)")
    print("MP4_FASTSTART=enabled for fixed, transformed and single-clip exports")
    print("OUTPUT_UPLOAD_CONCURRENCY=4 per job, configurable from 1 to 6")
    print("WORKFLOW_CONCURRENCY=parallel unique job IDs; duplicate job IDs share one group")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
