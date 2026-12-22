"""Check template selection and graceful exit while an SSE response is live."""
import argparse
import http.client
import json
import shutil
import signal
import socket
import tempfile
from pathlib import Path

from http_diff_test import BUNDLE, exchange, free_port, launch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    args = parser.parse_args()
    processes = {}
    with tempfile.TemporaryDirectory() as temp:
        model = Path(temp) / "bundle"
        shutil.copytree(BUNDLE, model)
        (model / "chat_template.jinja").write_text("hello")
        template = Path(temp) / "override.jinja"
        template.write_text("h")
        command = [args.server, "--model-path", model, "--fake-executor",
                   "--listen-port", str(free_port())]
        chat = dict(method="POST", path="/v1/chat/completions", accept="application/json",
                    body=json.dumps(dict(messages=[dict(role="user", content="world")])))
        with launch(command) as port:
            assert json.loads(exchange(port, chat)[2])["usage"]["prompt_tokens"] == 5
        with launch(command + ["--chat-template", template], processes=processes) as port:
            assert json.loads(exchange(port, chat)[2])["usage"]["prompt_tokens"] == 1
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            client.request("POST", "/v1/completions", json.dumps(
                dict(prompt="hello", raw=True, stream=True, ignore_eos=True, max_tokens=1024)))
            response = client.getresponse()
            assert response.status == 200 and response.readline().startswith(b"data: ")
            processes[port].send_signal(signal.SIGINT)
            rest = response.read()
            assert rest.endswith(b"data: [DONE]\n\n")
            assert b'"completion_tokens":1024' in rest
            client.close()
            assert processes[port].wait(timeout=10) == 0
            with socket.socket() as sock:
                assert sock.connect_ex(("127.0.0.1", port)) != 0


if __name__ == "__main__":
    main()
