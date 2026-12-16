"""
Makes one server use another one's FlashInfer tactics, so that a comparison changes only the model.

  python stages/13_profiling/seed_tactics.py --reference <log of server A> --target <log of server B>

At startup FlashInfer times several variants (tactics) of each NVFP4 matrix multiplication and keeps the fastest. They
add up partial sums in different orders, so their last bits differ. vLLM keys this cache by the whole engine
configuration, the model path included: a new checkpoint or flag tunes its own. Start B once with its final settings,
stop it, run this where the cache files are visible (inside the same container image and cache folder), and start B again.

B's own file is kept next to the new one. Shapes that only B has (a larger request limit adds some) keep B's tactics
with --keep-extra.
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path


def cache_file(log):
    match = re.search(r"Using FlashInfer autotune cache file: (\S+)", Path(log).read_text(errors="replace"))
    if not match:
        raise SystemExit(f"{log}: no 'Using FlashInfer autotune cache file' line")
    file = Path(match[1])
    if not file.is_file():
        raise SystemExit(f"{file} (from {log}) is not here: run this in the server's container")
    return file


def split(content):
    """(tactics, the file's own metadata entries, which start with "_")"""
    return ({k: v for k, v in content.items() if not k.startswith("_")},
            {k: v for k, v in content.items() if k.startswith("_")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--keep-extra", action="store_true")
    args = parser.parse_args()
    reference, target = cache_file(args.reference), cache_file(args.target)
    if reference == target:
        print("both servers already use the same cache file")
        return
    (wanted, info), (own, own_info) = (split(json.loads(f.read_text())) for f in (reference, target))
    if info.get("_metadata") != own_info.get("_metadata"):
        raise SystemExit("the caches come from different CUDA, cuBLAS or FlashInfer versions: their tactics are not "
                         "comparable")
    missing, extra = set(own) - set(wanted), set(wanted) - set(own)
    if extra or (missing and not args.keep_extra):
        raise SystemExit(f"the caches cover different shapes ({len(missing)} only in the target, {len(extra)} only in "
                         "the reference)")
    differ = sum(own[k] != v for k, v in wanted.items())
    backup = target.with_name(f"{target.stem}.{time.strftime('%Y%m%dT%H%M%S')}.own.json")
    shutil.copy2(target, backup)
    target.write_text(json.dumps({**own_info, **own, **wanted}, indent=2), encoding="utf-8")
    print(f"{differ} of {len(wanted)} tactics changed, {len(missing)} kept; the target's own file: {backup}\n"
          "In the next server log, check that the cache is loaded and nothing is tuned again.")


if __name__ == "__main__":
    main()
