"""
A streaming client for an OpenAI-compatible server (vLLM): one function per request, and a pool for many.

Every request returns what was generated and when: time to first token (TTFT), end-to-end time, token counts from the
server's own usage report, and time per output token (TPOT) = (end to end - TTFT) / (output tokens - 1). With
speculative decoding one streamed chunk can hold several tokens, so TPOT is never taken from the gaps between chunks.
"""

import asyncio
import json
import time

import httpx

# Long generations are normal with thinking on. A client timeout that resends such a request silently changes what is
# measured: keep it far above the longest generation.
TIMEOUT = httpx.Timeout(3600.0, connect=10.0)


def client(url, concurrency=64):
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    return httpx.AsyncClient(base_url=url.rstrip("/"), timeout=TIMEOUT, limits=limits)


async def served_model(http):
    """The name of the model the server offers."""
    response = await http.get("/v1/models")
    response.raise_for_status()
    return response.json()["data"][0]["id"]


async def stream(http, payload, path="/v1/chat/completions"):
    """
    Sends one request. Returns {"text", "reasoning", "finish_reason", "prompt_tokens", "output_tokens", "ttft_s",
    "e2e_s", "tpot_ms", "started" (epoch seconds)}; "error" instead if the request failed. With "return_token_ids" in the
    payload also "output_token_ids".
    """
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    text, reasoning, ids, finish, usage, first = [], [], [], None, None, None
    clock, started = time.time(), time.perf_counter()
    try:
        async with http.stream("POST", path, json=payload) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                return {"started": clock, "error": f"HTTP {response.status_code}: {body[:300]}"}
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                event = json.loads(line[len("data:"):])
                if "error" in event:
                    return {"started": clock, "error": str(event["error"])[:300]}
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {"content": choice.get("text")}
                    thought = delta.get("reasoning") or delta.get("reasoning_content")
                    if first is None and (delta.get("content") or thought or delta.get("tool_calls")):
                        first = time.perf_counter()
                    text.append(delta.get("content") or "")
                    reasoning.append(thought or "")
                    ids += choice.get("token_ids") or []
                    finish = choice.get("finish_reason") or finish
    except httpx.HTTPError as error:
        return {"started": clock, "error": f"{type(error).__name__}: {error}"}
    ended = time.perf_counter()
    if usage is None or finish is None:
        return {"started": clock, "error": "the stream ended early"}
    first, tokens = first or ended, usage["completion_tokens"]
    return {"text": "".join(text), "reasoning": "".join(reasoning), "finish_reason": finish,
            "prompt_tokens": usage["prompt_tokens"], "output_tokens": tokens,
            "ttft_s": first - started, "e2e_s": ended - started,
            "tpot_ms": 1000 * (ended - first) / (tokens - 1) if tokens > 1 else None, "started": clock,
            **({"output_token_ids": ids} if payload.get("return_token_ids") else {})}


async def complete(http, payload, path="/v1/chat/completions"):
    """
    One request without streaming, with the exact token ids the server read and wrote: {"text", "reasoning",
    "finish_reason", "prompt_token_ids", "output_token_ids"}, or {"error"}.
    """
    try:
        response = await http.post(path, json={**payload, "return_token_ids": True})
    except httpx.HTTPError as error:
        return {"error": f"{type(error).__name__}: {error}"}
    if response.status_code != 200:
        return {"error": f"HTTP {response.status_code}: {response.text[:300]}"}
    body = response.json()
    choice, message = body["choices"][0], body["choices"][0]["message"]
    return {"text": message.get("content") or "",
            "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
            "finish_reason": choice["finish_reason"], "prompt_token_ids": body.get("prompt_token_ids"),
            "output_token_ids": choice.get("token_ids")}


async def run_all(http, payloads, concurrency, on_result=None, send=stream):
    """Sends every payload, at most `concurrency` at a time, in order. on_result(index, result) runs as each finishes.
    send: stream or complete."""
    gate, results = asyncio.Semaphore(concurrency), [None] * len(payloads)

    async def one(index):
        async with gate:
            payload = payloads[index]
            results[index] = await send(http, payload() if callable(payload) else payload)
            if on_result:
                on_result(index, results[index])
    await asyncio.gather(*(one(i) for i in range(len(payloads))))
    return results
