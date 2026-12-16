"""
Indexes every evaluation set listed in configs/data.yaml, so that no calibration prompt or image overlaps one.

  python stages/02_calibration_data/build_eval_index.py

Writes <data>/evaluation_index/: one sorted table of 13-word hashes per set, and the perceptual hash of every image.
Add the evaluations you plan to run later too: a benchmark added after calibration was not checked.
"""

import argparse

import numpy as np

from llmopt import config
from llmopt.data.filters import ngram_hashes, open_image, perceptual_hash


def texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from texts(item)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from datasets import Image, load_dataset
    out, images = config.path("data") / "evaluation_index", []
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in config.load_config("data.yaml")["evaluations"].items():
        rows = load_dataset(spec["id"], data_files=spec["files"], split="train",
                            verification_mode="no_checks")      # the dataset card lists splits that are not read here
        rows = rows.select_columns(spec.get("text", []) + spec.get("images", []))
        for column in spec.get("images", []):
            rows = rows.cast_column(column, Image(decode=False))
        grams, pictures = [np.empty(0, np.uint64)], 0
        for row in rows:
            grams += [np.unique(ngram_hashes(t)) for c in spec.get("text", []) for t in texts(row[c])]
            for column in spec.get("images", []):
                if row[column]:
                    images.append(perceptual_hash(open_image(row[column])))
                    pictures += 1
        table = np.unique(np.concatenate(grams))
        np.save(out / f"{name}.npy", table)
        print(f"{name:14s} {len(rows):6,d} items  {len(table):12,d} word sequences  {pictures:6,d} images", flush=True)
    np.savez(out / "images.npz", hashes=np.array(images, np.uint64))
    config.write_record(out, "build_eval_index")


if __name__ == "__main__":
    main()
