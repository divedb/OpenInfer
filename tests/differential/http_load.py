"""Compare host HTTP throughput on the mock bundle using persistent clients."""
import argparse
import contextlib
import http.client
import json
import multiprocessing
import statistics
import time

from http_diff_test import BUNDLE, free_port, launch


def run_client(port, streaming, count):
    body = json.dumps(dict(prompt="hello", raw=True, stream=streaming,
                           seed=1, max_tokens=5))
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        for _ in range(count):
            client.request("POST", "/v1/completions", body,
                           {"Content-Type": "application/json"})
            reply = client.getresponse()
            data = reply.read()
            if reply.status != 200 or b'"completion_tokens":5' not in data:
                raise ValueError((reply.status, data))
            if streaming and not data.endswith(b"data: [DONE]\n\n"):
                raise ValueError("incomplete stream")
    finally:
        client.close()


def measure(pool, servers, clients, streaming, count):
    # Alternate the order so neither implementation always goes first.
    samples = {name: [] for name, _ in servers}
    for iteration in range(5):
        for name, port in servers[::(-1) ** iteration]:
            work = [(port, streaming, count)] * clients
            start = time.perf_counter()
            pool.starmap(run_client, work, chunksize=1)
            samples[name].append(clients * count / (time.perf_counter() - start))
    kind = "SSE" if streaming else "JSON"
    rates = "  ".join(f"{name} {statistics.median(values):.0f} req/s"
                      for name, values in samples.items())
    print(f"{clients} client(s)  {kind}  {rates}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--requests", type=int, default=500,
                        help="requests per client in each of five rounds")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    # Start the clients before launch() creates its output reader threads.
    with multiprocessing.Pool(8) as pool, contextlib.ExitStack() as stack:
        cpp = stack.enter_context(launch([
            args.server, "--model-path", BUNDLE, "--fake-executor",
            "--listen-port", str(free_port()), "--max-context-window", "32"]))
        rust = stack.enter_context(launch([args.reference, BUNDLE], reference=True))
        servers = [("OpenInfer", cpp), ("Rust", rust)]
        for _, port in servers:
            for streaming in (False, True):
                run_client(port, streaming, 20)
        for clients in (1, 8):
            for streaming in (False, True):
                measure(pool, servers, clients, streaming, args.requests)


if __name__ == "__main__":
    main()
