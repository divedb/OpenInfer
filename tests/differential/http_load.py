"""Compare host HTTP throughput on the mock bundle using persistent clients."""
import argparse
import contextlib
import http.client
import json
import multiprocessing
import statistics
import time

from http_diff_test import BUNDLE, launch


def run_client(port, streaming, count, tokens):
    body = json.dumps(dict(prompt="hello", raw=True, stream=streaming,
                           seed=1, max_tokens=tokens))
    usage = f'"completion_tokens":{tokens}'.encode()
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        for _ in range(count):
            client.request("POST", "/v1/completions", body,
                           {"Content-Type": "application/json"})
            reply = client.getresponse()
            data = reply.read()
            if reply.status != 200 or usage not in data:
                raise ValueError((reply.status, data))
            if streaming and not data.endswith(b"data: [DONE]\n\n"):
                raise ValueError("incomplete stream")
    finally:
        client.close()


def measure(pool, servers, clients, streaming, count, tokens):
    # Alternate the order so neither implementation always goes first.
    samples = {name: [] for name, _ in servers}
    for iteration in range(5):
        for name, port in servers[::(-1) ** iteration]:
            work = [(port, streaming, count, tokens)] * clients
            start = time.perf_counter()
            pool.starmap(run_client, work, chunksize=1)
            samples[name].append(clients * count / (time.perf_counter() - start))
    kind = "SSE" if streaming else "JSON"
    rates = []
    for name, values in samples.items():
        low, median, high = statistics.quantiles(values, method="inclusive")
        rates.append(f"{name} {median:.0f} req/s [{low:.0f}, {high:.0f}]")
    print(f"{clients} client(s)  {tokens} tokens  {kind}  " + "  ".join(rates),
          flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--requests", type=int, default=500,
                        help="requests per client in each of five rounds")
    parser.add_argument("--token-slope", action="store_true",
                        help="also measure one-token requests and estimate the "
                             "extra time per token for a single client")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    # Start the clients before launch() creates its output reader threads.
    with multiprocessing.Pool(8) as pool, contextlib.ExitStack() as stack:
        cpp = stack.enter_context(launch([
            args.server, "--model-path", BUNDLE, "--fake-executor",
            "--max-context-window", "32"]))
        rust = stack.enter_context(launch([args.reference, BUNDLE], reference=True))
        servers = [("OpenInfer", cpp), ("Rust", rust)]
        for _, port in servers:
            for streaming in (False, True):
                run_client(port, streaming, 20, 5)
        for clients in (1, 8):
            for streaming in (False, True):
                if args.token_slope and clients == 1:
                    short = measure(pool, servers, clients, streaming, args.requests, 1)
                full = measure(pool, servers, clients, streaming, args.requests, 5)
                if args.token_slope and clients == 1:
                    # Reciprocal throughput is mean request time with one
                    # outstanding request. This includes client and model work.
                    for name, _ in servers:
                        slopes = [(1 / b - 1 / a) * 1e6 / 4
                                  for a, b in zip(short[name], full[name])]
                        print(f"  {name} {statistics.median(slopes):.2f} us/extra token",
                              flush=True)


if __name__ == "__main__":
    main()
