<h1 align="center">API Guide</h1>
<p align="center">Requests, action output and session management</p>
<p align="center"><strong>English</strong> · <a href="API.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server</a> · <a href="INSTALL.md">Installation</a> · <a href="CONFIGURATION.md">Configuration</a></p>

Run the examples from `server/` after installing and starting the service.

<a id="using-the-server"></a>

## 1. Send the Current Frame

The server owns one session and its history/KV cache. Send the **system prompt and current user turn (one frame)** with each request; earlier turns in `messages` are ignored.

Prepare `frame.jpg` in the `server/` directory and run this example after the server is ready. The [training prompt template](../sash/assets/default_prompt.txt) requires two replacements: `<thinking_mode>` is `Adaptive Thinking` for the default mode or `Instant` for `--no-reasoning`; `<instruction>` is your task.

```python
import base64, json, urllib.request
from pathlib import Path

system = (Path("sash/assets/default_prompt.txt").read_text(encoding="utf-8")
          .replace("<thinking_mode>", "Adaptive Thinking")
          .replace("<instruction>", "Find the car."))
frame = base64.b64encode(Path("frame.jpg").read_bytes()).decode()
body = {
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame}},
        ]},
    ],
    "max_tokens": 512,
}
request = urllib.request.Request("http://localhost:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

## 2. Read the Response

A reply contains an optional thought followed by one action covering **six 33 ms slices**:

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` is the total mouse movement over the six slices; each slice lists the keys held. The server validates that envelope with `sash.protocol.action_validation.validate_action_reply(reply)` and never publishes a reply it cannot execute; the client splits the totals over the frames and presses the keys. The full split of duties is in the [client and server contract](CONTRACT.md).

## 3. Manage the Session

A changed system prompt, `POST /reset`, or 10 seconds of inactivity by default starts a new session. The idle timeout is configurable. One request runs at a time; a concurrent request receives **HTTP 409**.

<details>
<summary><strong>API endpoints and request options</strong></summary>

| Endpoint / field | Meaning |
|---|---|
| `POST /v1/chat/completions` | OpenAI-style chat completion; `stream: true` returns SSE after the entire turn has been validated |
| `max_tokens` / `max_completion_tokens` | Output budget; the server clamps it to its own cap |
| `action_only` | Optional; must agree with the server's mode, otherwise HTTP 400. The mode comes from `GET /health` |
| `POST /reset` | Drop the conversation |
| `POST /warmup` | Apple Silicon only: prefill the client's system prompt, so the first action does not pay for it |
| `GET /health` | Engine, mode, cache and kernel status |

In reasoning mode the response always carries `reasoning_context`: the sparse
prefix the server actually used, with `image_ref` placeholders instead of
base64 frames. The client needs it to line its logs up with the frames it
saved, so it is not optional and not requested per turn.

For the rank serving the HTTP API (`tp_rank`), `/health` and the startup log report `gpu` (name), `gpu_device_index` (process-local CUDA or HIP index), `gpu_uuid`, and `gpu_pci_address` (PCI domain, bus and slot). The UUID and PCI address can be `null` when the runtime does not provide them.

</details>
