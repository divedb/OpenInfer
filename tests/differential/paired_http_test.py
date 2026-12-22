"""Run standalone, prefill, decode and router as separate CPU processes."""
import argparse
import concurrent.futures
import contextlib
import http.client
import json
import shutil
import signal
import socket
import tempfile
import time
from pathlib import Path

from http_diff_test import BUNDLE, exchange, launch


@contextlib.contextmanager
def tiny_bundle():
    # Real Qwen hybrid geometry at a size suitable for CPU staging.
    with tempfile.TemporaryDirectory() as directory:
        for path in BUNDLE.iterdir():
            shutil.copy(path, directory)
        config = dict(
            model_type="qwen3_5_moe", attention_dropout=0.0, eos_token_id=99,
            full_attention_interval=2, head_dim=8, hidden_act="silu",
            hidden_size=32, initializer_range=0.02, linear_conv_kernel_dim=4,
            linear_key_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_value_head_dim=8, mamba_ssm_dtype="float32",
            max_position_embeddings=512, moe_intermediate_size=32,
            num_attention_heads=4, num_experts=4, num_experts_per_tok=2,
            num_hidden_layers=4, num_key_value_heads=2, partial_rotary_factor=0.5,
            rms_norm_eps=0.000001, rope_theta=5000000.0,
            shared_expert_intermediate_size=32, torch_dtype="bfloat16",
            use_cache=True, vocab_size=128)
        (Path(directory) / "config.json").write_text(json.dumps(config))
        yield directory


def row(**body):
    return dict(method="POST", path="/v1/completions", accept="application/json",
                body=json.dumps(body))


def capture_destination(decode, request, shutdown=None):
    # Hold a destination PUT open. Drop the requesting client before any
    # transfer, then check that a late PUT cannot write into a recycled slot.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        client = http.client.HTTPConnection("127.0.0.1", decode, timeout=10)
        client.request("POST", "/", json.dumps(dict(
            request, prefill_host="127.0.0.1", prefill_port=listener.getsockname()[1])))
        peer, _ = listener.accept()
        with peer, peer.makefile("rb") as stream:
            peer.settimeout(10)
            assert stream.readline().startswith(b"PUT /prefills/stale/destination ")
            headers = http.client.parse_headers(stream)
            manifest = stream.read(int(headers["Content-Length"])).decode()
            name = json.loads(manifest)["destination"]["mooncake"]["endpoint"]
            staging = Path("/dev/shm") / ("openinfer-" + name)
            assert staging.exists()
            if shutdown:
                shutdown.send_signal(signal.SIGTERM)
                assert shutdown.wait(timeout=8) == 0
            client.close()
            for _ in range(500):
                if not staging.exists():
                    break
                time.sleep(0.01)
            assert not staging.exists(), "abandoned decode retained its cache reservation"
        return manifest


def check_failures(prefill, decode, bootstrap):
    assert exchange(prefill, row(prompt="h", seed=1))[0] == 400
    assert exchange(bootstrap, row(prompt="h"))[0] == 404
    assert exchange(decode, row(prompt="h", prefill_host="127.0.0.1"))[0] == 400
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        request = dict(prompt="h", raw=True, request_id="mismatch", seed=7)
        future = pool.submit(exchange, prefill, row(**request))
        wrong = dict(request, prompt="e", prefill_host="127.0.0.1", prefill_port=bootstrap)
        assert exchange(decode, row(**wrong))[0] == 500
        error = future.result()
        assert error[0] == 400 and "digest" in error[2], error

        request["request_id"] = "stale"
        manifest = capture_destination(decode, request)
        future = pool.submit(exchange, prefill, row(**request))
        response = exchange(bootstrap, dict(method="PUT", path="/prefills/stale/destination",
                                            accept="application/json", body=manifest))
        assert response[0] == 400 and "stale" in response[2], response
        assert future.result()[0] == 400

        request["request_id"] = "finish"
        request["max_tokens"] = 1
        future = pool.submit(exchange, prefill, row(**request))
        single = exchange(decode, row(**request, prefill_host="127.0.0.1", prefill_port=bootstrap))
        receipt = json.loads(future.result()[2])
        assert receipt["finished"] and receipt["first_token"] == 0
        assert receipt["transferred_tokens"] == 1 and receipt["transferred_bytes"] > 0
        assert json.loads(single[2])["response"] == "h"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--router", required=True)
    args = parser.parse_args()
    with contextlib.ExitStack() as stack:
        model = stack.enter_context(tiny_bundle())

        processes = {}

        def start(role, bootstrap=None):
            args_for_role = [args.server, "--model-path", model, "--fake-executor",
                             "--task-limit", "1",
                             "--shutdown-timeout", "1"]
            if role != "standalone":
                args_for_role += ["--execution-role", role, "--mooncake-peer-name", role,
                                  "--bootstrap-ip", "127.0.0.1"]
            if bootstrap is not None:
                args_for_role.extend(["--prefill-port", str(bootstrap)])
            return stack.enter_context(launch(
                args_for_role, processes=processes, prefill=role == "prefill"))

        baseline = start("standalone")
        prefill, bootstrap = start("prefill")
        decode = start("decode", bootstrap)
        router = stack.enter_context(launch([
            args.router, "--listen-port", "0", "--prefill-port", str(bootstrap),
            "--prefill-url", f"http://127.0.0.1:{prefill}/v1/completions",
            "--decode-url", f"http://127.0.0.1:{decode}/v1/completions"]))
        check_failures(prefill, decode, bootstrap)
        for text in ["h", "hello", "hello" * 16]:
            for streaming in [False, True]:
                for tokens in [1, 3, 16]:
                    request = row(prompt=text, raw=True, stream=streaming, max_tokens=tokens)
                    expected = exchange(baseline, request)
                    actual = exchange(router, request)
                    assert expected[0] == 200 and expected == actual, (expected, actual)
        chat = row(messages=[dict(role="user", content="hello")], seed=8, stream=True)
        chat["path"] = "/v1/chat/completions"
        assert exchange(baseline, chat) == exchange(router, chat)
        assert exchange(router, row(prompt="hello", phase="x", disagg=True,
                                    prefill_port=1, request_id="bad/id"))[0] == 200
        chat["method"] = "PUT"
        assert exchange(router, chat)[0] == 404
        # Shut down the decoder while a peer still holds the PUT.
        capture_destination(decode, dict(prompt="h", seed=1, request_id="stale"),
                            shutdown=processes[decode])
        print("Standalone and paired token streams and usage matched after failure recovery")


if __name__ == "__main__":
    main()
