"""Seed the actual local Qwen chat-completions payload and audit each generation."""
import asyncio
from copy import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def _encode(value):
    # Preserve dictionary order: the model's template renders tool schemas as JSON.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _hash(value):
    return hashlib.sha256(_encode(value)).hexdigest()


class ChatSequence:
    def __init__(self, *, base_seed, suite, task, scene_seed, journal, role):
        self.key = ["rsivla-qwen-v1", int(base_seed), suite, int(task), int(scene_seed), role]
        self.role = role
        self.journal = Path(journal)
        self.index = 1

    def prepare(self, payload):
        if payload.get("stream"):
            raise ValueError("The reproducible planner requires non-streaming Qwen calls")
        # A rejected request or an SDK retry reuses the seed until one reply completes.
        seed = int(_hash([*self.key, self.index])[:8], 16) & 0x7fffffff
        return {**payload, "temperature": payload.get("temperature", 1.0),
                "top_p": payload.get("top_p", 0.95), "top_k": payload.get("top_k", 20),
                "seed": seed}

    def complete(self, payload, response):
        decisions = []
        for choice in response["choices"]:
            message = choice["message"]
            # vLLM otherwise assigns random IDs that Pydantic feeds back on the next turn.
            for pos, call in enumerate(message.get("tool_calls") or ()):
                call["id"] = f"call_{self.index}_{choice['index']}_{pos}"
            decisions.append({"message": message, "finish_reason": choice["finish_reason"]})
        params = {key: payload[key] for key in ("temperature", "top_p", "top_k", "seed")}
        entry = {"role": self.role, "index": self.index, "seed": params["seed"], "params": params,
                 "request_sha256": _hash(payload), "response_sha256": _hash(decisions),
                 "message_sha256": [_hash(message) for message in payload["messages"]],
                 "tools_sha256": _hash(payload.get("tools")),
                 "settings_sha256": _hash({k: v for k, v in payload.items() if k not in {"messages", "tools"}})}
        with self.journal.open("a", encoding="utf-8") as out:
            out.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.index += 1
        return response


def _content_headers(headers):
    return [(k, v) for k, v in headers.multi_items()
            if k.lower() not in {"content-length", "content-encoding", "transfer-encoding"}]


def _http_transport(sequence, backend=None):
    # Keep reflection-only workers free of planner-runtime dependencies.
    import httpx

    class SeededTransport(httpx.AsyncBaseTransport):
        def __init__(self):
            self.backend = backend or httpx.AsyncHTTPTransport(trust_env=False)
            self.lock = asyncio.Lock()

        async def handle_async_request(self, request):
            if request.method != "POST" or request.url.path.rstrip("/") != "/v1/chat/completions":
                raise ValueError(f"Unexpected Qwen request: {request.method} {request.url.path}")
            async with self.lock:
                payload = sequence.prepare(json.loads(await request.aread()))
                wire = httpx.Request(request.method, request.url, headers=_content_headers(request.headers),
                                     content=_encode(payload), extensions=request.extensions)
                resp = await self.backend.handle_async_request(wire)
                if not resp.is_success:
                    return resp
                try:
                    body = sequence.complete(payload, json.loads(await resp.aread()))
                    return httpx.Response(resp.status_code, headers=_content_headers(resp.headers),
                                          content=_encode(body), extensions=resp.extensions)
                finally:
                    await resp.aclose()

        async def aclose(self):
            await self.backend.aclose()

    return SeededTransport()


def _tool_observations_without_clocks(tool_result):
    original = tool_result._build_content_blocks

    def build(result):
        raw = result.result
        if not isinstance(raw, dict) or not isinstance(raw.get("log"), dict):
            return original(result)
        # Remove wall clocks BEFORE text truncation. The complete measured timings
        # stay in result.result, states.json, and the per-process timing logs.
        visible = raw.copy()
        visible.pop("agent_elapsed_s", None)
        visible["log"] = {k: v for k, v in raw["log"].items() if k != "elapsed_s"}
        prompt_result = copy(result)
        prompt_result.result = visible
        return original(prompt_result)

    tool_result._build_content_blocks = build


def install_planner(run_qwen, *, base_seed, suite, task, scene_seed, journal):
    """Install in one fresh episode process before constructing the planner."""
    import httpx
    from rpent.tools.toolkit import ToolResult

    if run_qwen.httpx is not httpx:
        raise RuntimeError("Qwen seeded HTTP client already installed or replaced")
    sequence = ChatSequence(base_seed=base_seed, suite=suite, task=task, scene_seed=scene_seed,
                            journal=journal, role="planner")
    run_qwen.httpx = SimpleNamespace(
        AsyncClient=lambda **kwargs: httpx.AsyncClient(transport=_http_transport(sequence), **kwargs))
    _tool_observations_without_clocks(ToolResult)


def reflection_transport(post, *, base_seed, suite, task, scene_seed, journal):
    """Supply to generate_reflection(..., transport=...) when regenerating memories."""
    sequence = ChatSequence(base_seed=base_seed, suite=suite, task=task, scene_seed=scene_seed,
                            journal=journal, role="reflection")

    def send(url, payload, timeout_s):
        prepared = sequence.prepare(payload)
        return sequence.complete(prepared, post(url, prepared, timeout_s))

    return send
