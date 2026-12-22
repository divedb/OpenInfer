"""Replay HTTP requests against OpenInfer and optionally the live Rust oracle."""
import argparse
import concurrent.futures
import contextlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import subprocess
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests/data/llama3-mock-bundle"
CORPUS = ROOT / "tests/data/http_corpus.jsonl"


@contextlib.contextmanager
def launch(command, *, reference=False, processes=None, prefill=False):
    # RuntimeOptions rejects port zero. Reserve distinct candidates until
    # just before spawning, then retry only a confirmed bind collision.
    with contextlib.ExitStack() as stack:
        for attempt in range(5):
            args = list(command)
            ports = {}
            if "--fake-executor" in args:
                with contextlib.ExitStack() as reservations:
                    flags = ["--listen-port"]
                    if prefill:
                        flags.append("--prefill-port")
                    for flag in flags:
                        sock = reservations.enter_context(socket.socket())
                        sock.bind(("127.0.0.1", 0))
                        ports[flag] = sock.getsockname()[1]
                        args.extend([flag, str(ports[flag])])
            try:
                port = stack.enter_context(_launch_once(args, reference, processes))
                break
            except RuntimeError as error:
                if (attempt == 4 or "--fake-executor" not in args or
                        not re.search(r"failed to listen on 127\.0\.0\.1:\d+: Address already in use",
                                      str(error))):
                    raise
        yield (port, ports["--prefill-port"]) if prefill else port


@contextlib.contextmanager
def _launch_once(command, reference, processes):
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENINFER_")}
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log,
                                text=True, env=env)
        ports = queue.Queue()

        def read_output():
            for line in proc.stdout:
                if line.startswith("Listening on "):
                    ports.put(int(line.rsplit(":", 1)[-1]))
            ports.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            port = ports.get(timeout=30)
            if port is None:
                log.seek(0)
                raise RuntimeError(log.read().decode())
            if processes is not None:
                processes[port] = proc
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            reader.join()
            log.seek(0)
            output = log.read()
            if proc.returncode != (-signal.SIGTERM if reference else 0) or any(
                    marker in output for marker in (b"runtime error:", b"WARNING: ThreadSanitizer",
                                                    b"ERROR: AddressSanitizer")):
                log.seek(0)
                raise RuntimeError(log.read().decode())


def exchange(port, row):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(row["method"], row["path"], row["body"].encode(),
                     {"Accept": row["accept"], "Content-Type": "application/json"})
        reply = conn.getresponse()
        body = reply.read().decode()
        if body.startswith("data: "):
            if not body.endswith("data: [DONE]\n\n"):
                raise ValueError("truncated SSE")
            frames = []
            for frame in body[:-2].split("\n\n"):
                if not frame.startswith("data: "):
                    raise ValueError(frame)
                data = frame[6:]
                if data != "[DONE]":
                    # Keep every other byte, including escapes and key order.
                    data, count = re.subn(r',"p":"[a-z0-9]{0,49}"}$', "}", data)
                    if count != 1:
                        raise ValueError(f"invalid SSE padding in {frame}")
                frames.append("data: " + data + "\n\n")
            body = "".join(frames)
        return [reply.status, reply.getheader("content-type"), body]
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--reference", help="path to the Rust http-reference binary")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and not args.reference:
        parser.error("--record requires --reference")
    rows = [json.loads(line) for line in CORPUS.read_text().splitlines()]
    if len(rows) < 200:
        raise ValueError("incomplete HTTP corpus")
    with contextlib.ExitStack() as stack:
        actual = stack.enter_context(launch([
            args.server, "--model-path", BUNDLE, "--fake-executor",
            "--max-context-window", "32"]))
        oracle = None
        if args.reference:
            oracle = stack.enter_context(launch([args.reference, BUNDLE], reference=True))
        failures = []
        for index, row in enumerate(rows):
            if oracle:
                expected = exchange(oracle, row)
                if args.record:
                    row["expected"] = expected
                elif expected != row["expected"]:
                    raise AssertionError((index, "Rust fixture drift", expected))
            received = exchange(actual, row)
            if received != row["expected"]:
                failures.append((index, row, received))
        if failures:
            raise AssertionError((len(failures), failures[:3]))
        barrier = threading.Barrier(64, timeout=20)

        def concurrent_request(row):
            barrier.wait()
            if exchange(actual, row) != row["expected"]:
                raise AssertionError(row)

        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            list(pool.map(concurrent_request, rows[:64]))
        if args.record:
            CORPUS.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
        print(f"Matched {len(rows)} HTTP responses and 64 concurrent requests")


if __name__ == "__main__":
    main()
