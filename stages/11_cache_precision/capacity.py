"""
How many requests fit in the KV cache, from a server's log.

  python stages/11_cache_precision/capacity.py workspace/results/server/<model>_final_<time>.log
  python stages/11_cache_precision/capacity.py <log of a server with --kv-cache-dtype fp8> --kv-bytes 1

On a hybrid model the two caches cost differently: K and V grow with a request's tokens, while its recurrent states take
the same room whatever its length. With prefix caching and --drafts k, vLLM keeps 2 + k copies of the states.
"""

import argparse
import json

from llmopt import config
from llmopt.serving.metrics import cache_layout, requests_that_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--drafts", type=int, default=4, help="draft tokens per step; 0 without speculation")
    parser.add_argument("--kv-bytes", type=int, default=2, choices=[1, 2], help="1 for an FP8 KV cache")
    parser.add_argument("--lengths", type=int, nargs="*", default=[8192, 12288, 16384, 24576, 32768],
                        help="tokens per request, prompt and output")
    args = parser.parse_args()
    text = json.loads((config.model_path(weights=False) / "config.json").read_text(encoding="utf-8"))["text_config"]
    for log in args.logs:
        layout = cache_layout(log)
        print(f"{log}\n   {layout['memory_gib']:.1f} GiB, {layout['tokens']:,} tokens by vLLM's count, blocks of "
              f"{layout['block_tokens']} tokens")
        if layout["block_tokens"]:
            for length, count in requests_that_fit(layout, text, args.lengths, args.drafts, args.kv_bytes).items():
                print(f"   {length:6,d} tokens per request: {count} requests")


if __name__ == "__main__":
    main()
