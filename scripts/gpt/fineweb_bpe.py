"""FineWeb-Edu in the page's alphabet and gradopsy's own BPE, for the teacher and its students.

python scripts/gpt/fineweb_bpe.py [shards]

Every document is cleaned into the page's alphabet (lowercase, 41 characters), the merges are
learned on its first 20M characters, and the rest is encoded in parallel. The first two row groups
are held out."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gradopsy.data import clean_characters
from gradopsy.data.bpe import BPE

RAW = ROOT / "data" / "raw" / "fineweb"
OUT = ROOT / "data" / "processed" / "fineweb-bpe"
BPE_PATH = ROOT / "demos" / "public" / "language" / "bpe-fineweb.json"
SIZE = 2048
SAMPLE = 20_000_000
VAL_GROUPS = 2
MIN_LINE = 40
TABLE_WORDS = {"align", "rowspan", "colspan", "bgcolor", "valign"}

bpe = None


def clean_article(text):
    lines = []

    for line in clean_characters(text).split("\n"):
        line = " ".join(line.split())
        line = line.replace(" .", ".").replace(" ,", ",")

        # rows of tables left over from the markup
        if TABLE_WORDS & set(line.split()):
            continue
        if len(line) >= MIN_LINE:
            lines.append(line)

    return "\n".join(lines)


def clean_group(job):
    path, g = job
    texts = pq.ParquetFile(path).read_row_group(g, columns=["text"]).column("text").to_pylist()
    return "".join(a + "\n" for a in map(clean_article, texts) if a)


def encode_group(job):
    global bpe
    if bpe is None:
        bpe = BPE.load(BPE_PATH)
    return np.array(bpe.encode(clean_group(job)), dtype=np.uint16)


def main():
    shards = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    paths = [hf_hub_download("HuggingFaceFW/fineweb-edu", f"sample/10BT/{s:03d}_00000.parquet",
                             repo_type="dataset", local_dir=RAW) for s in range(shards)]
    jobs = [(p, g) for p in paths for g in range(pq.ParquetFile(p).num_row_groups)]

    if not BPE_PATH.exists():
        sample, k = "", VAL_GROUPS
        while len(sample) < SAMPLE:
            sample += clean_group(jobs[k])
            k += 1
        BPE.train(sample[:SAMPLE], SIZE).save(BPE_PATH)
        print(f"{SIZE} tokens learned on {SAMPLE:,} characters", flush=True)

    with Pool(14) as pool:
        OUT.mkdir(parents=True, exist_ok=True)
        train, val = open(OUT / "train.bin", "wb"), open(OUT / "val.bin", "wb")
        total = 0
        for k, ids in enumerate(pool.imap(encode_group, jobs, chunksize=4)):
            ids.tofile(val if k < VAL_GROUPS else train)
            total += len(ids)
            if k % 100 == 0:
                print(f"group {k + 1}/{len(jobs)}  {total / 1e9:.2f}B tokens", flush=True)
        train.close()
        val.close()

    (OUT / "meta.json").write_text(json.dumps({"vocab": SIZE, "bpe": str(BPE_PATH.relative_to(ROOT))}))
    print(f"{total:,} tokens")


if __name__ == "__main__":
    main()
