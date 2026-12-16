"""The client, the load analysis, the launcher and the attention split rule. No server and no GPU."""

import asyncio
import json
import types

import httpx
import pytest

from llmopt.data import allocate, shared_instructions
from llmopt.eval import benchmarks
from llmopt.eval.client import run_all, stream
from llmopt.serving import launch
from llmopt.serving.site import llmopt_xqa_split as split


def answer(request):
    """A small OpenAI-compatible server."""
    if json.loads(request.content).get("model") == "missing":
        return httpx.Response(404, text="no such model")
    events = [{"choices": [{"delta": {"reasoning": "hm"}}]}, {"choices": [{"delta": {"content": "Answer: B"}}]},
              {"choices": [{"delta": {}, "finish_reason": "stop"}]},
              {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 5}}]
    return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")


def test_client_reads_a_stream_and_reports_errors():
    async def ask():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://test") as http:
            return await run_all(http, [{"model": "m"}, lambda: {"model": "missing"}], 2, send=stream)
    good, bad = asyncio.run(ask())
    assert (good["text"], good["reasoning"], good["finish_reason"]) == ("Answer: B", "hm", "stop")
    assert (good["prompt_tokens"], good["output_tokens"]) == (7, 5) and good["ttft_s"] <= good["e2e_s"]
    assert "404" in bad["error"]


@pytest.mark.parametrize("kind, reference, response, right", [
    ("letter", "B", "I think so.\nAnswer: B", 1), ("letter", "B", "Answer: A", 0), ("letter", "B", "", 0),
    ("integer", "042", "so\nAnswer: 42", 1), ("integer", "42", r"\boxed{43}", 0),
    ("contains", ["Exit 12"], "It reads: EXIT  12.", 1), ("open", "3.14", "Answer: 3.15", 1), ("open", "cat", "Answer: dog", 0)])
def test_scorers(kind, reference, response, right):
    assert benchmarks.score({"kind": kind, "answer": reference}, response) == right


def test_steady_window_leaves_out_ramp_up_and_drain(stage):
    """Two requests in flight, 10 s each; the first two wait 5 s for their first token, the others 1 s."""
    rows = [{"started": 10.0 * (i // 2) + i % 2 * 0.1, "ttft_s": 5.0 if i < 2 else 1.0, "tpot_ms": 10.0, "e2e_s": 10.0}
            for i in range(20)]
    samples = [{"t": float(t), "generation_tokens_total": 100.0 * t, "num_requests_running": 2.0,
                "num_preemptions_total": 0.0} for t in range(0, 101, 2)]
    result = stage("12_load/analyse.py").summarize(rows, samples, 2)
    assert result["window_s"] == pytest.approx(85.0) and result["requests_in_window"] == 18
    assert result["output_tokens_per_s"] == pytest.approx(100.0) and result["ttft_p95_s"] == 1.0


def test_load_requests_keep_the_mix(stage):
    groups = {"a": list("a" * 70), "b": list("b" * 30)}
    mixed = stage("12_load/make_requests.py").interleave(groups, {"a": 0.7, "b": 0.3})
    assert len(mixed) == 100 and all(abs(mixed[:n].count("b") - 0.3 * n) <= 1 for n in range(1, 101))
    assert allocate(10, {"a": 2, "b": 1}) == {"a": 7, "b": 3}
    common = "rule\n" * 500
    assert shared_instructions([[{"role": "user", "content": common + x}] for x in ("one", "two")]) == common


def test_launcher_turns_a_profile_into_options():
    options, environment = launch.settings("under_load")
    line = launch.command_line(options)
    assert environment == {"LLMOPT_XQA_SPLIT": "fixed:12"} and "environment" not in options
    assert json.loads(line[line.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 4}
    assert launch.given(["--max-num-seqs", "64", "--kv_cache_dtype=fp8"]) == {"max-num-seqs", "kv-cache-dtype"}


def test_split_rules():
    assert [split.original_splits(188, b, 4) for b in (1, 8, 24, 40)] == [47, 5, 1, 1]
    assert split.choose_splits(split.parse_rule("fixed:12"), 188, 32, 4) == 12
    assert split.choose_splits(split.parse_rule("table:32=8"), 188, 16, 4) == split.original_splits(188, 16, 4)
    assert split.parse_rule("off") is None
    with pytest.raises(ValueError):
        split.parse_rule("twelve")


def test_split_patch_changes_only_the_split():
    torch = pytest.importorskip("torch")
    calls = []
    decode = types.SimpleNamespace(xqa=lambda *args, **options: calls.append((args, options)))
    assert split.patch_module(decode, ("fixed", 12)) and not split.patch_module(decode, ("fixed", 12))
    q, lengths = torch.zeros(32, 1, 24, 256), torch.zeros(32, 1)
    scratch = torch.zeros(394 * 2**20, dtype=torch.uint8, device="meta")
    arguments = (q, "k", "v", "pages", lengths, "out", scratch, "semaphores", 4, 16)
    decode.xqa(*arguments, sm_count=188, q_seq_len=1, rest="kept")
    assert calls[-1][0] == arguments and calls[-1][1] == {"sm_count": 12 * 32 * 4, "q_seq_len": 1, "rest": "kept"}
    decode.xqa(*arguments[:6], torch.zeros(8, dtype=torch.uint8), *arguments[7:], sm_count=188, q_seq_len=1)
    assert calls[-1][1]["sm_count"] == 188                          # too little scratch memory: unchanged
    decode.xqa("another signature", sm_count=188)
    assert calls[-1] == (("another signature",), {"sm_count": 188})
