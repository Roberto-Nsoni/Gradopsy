"""The teacher's view of the stretch the students read: its 16 likeliest next tokens at every position.

python scripts/gpt/label.py

Row i holds what the teacher expects after token i, having read up to 512 tokens before it (the
students read 64): windows of 1,024 that overlap by half, keeping the second half of each."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gpt import GPT, T

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "fineweb-bpe"
STRETCH = 100_000_000       # as in scripts/train_student.py
K = 16
BATCH = 32


@torch.no_grad()
def main():
    saved = torch.load(ROOT / "data" / "teacher-final.pt")
    net = GPT(saved["vocab"], T, saved["width"], saved["layers"]).cuda()
    net.load_state_dict(saved["net"])
    net.eval()

    ids = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:STRETCH + 1]
    top = np.lib.format.open_memmap(DATA / "teacher-ids.npy", mode="w+", dtype=np.uint16, shape=(STRETCH, K))
    probs = np.lib.format.open_memmap(DATA / "teacher-p.npy", mode="w+", dtype=np.float16, shape=(STRETCH, K))

    half = T // 2
    starts = list(range(0, STRETCH - T + 1, half))
    for b in range(0, len(starts), BATCH):
        group = starts[b:b + BATCH]
        x = torch.from_numpy(np.stack([ids[s:s + T] for s in group]).astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x)
        p, i = torch.softmax(z.float(), dim=-1).topk(K, dim=-1)
        p, i = p.half().cpu().numpy(), i.cpu().numpy().astype(np.uint16)
        for k, s in enumerate(group):
            keep = 0 if s == 0 else half              # the first window has nothing before it
            top[s + keep:s + T] = i[k, keep:]
            probs[s + keep:s + T] = p[k, keep:]
        if b % (BATCH * 500) == 0:
            print(f"{group[-1] / STRETCH:.0%}", flush=True)

    top.flush()
    probs.flush()
    mass = float(probs[::1000].astype(np.float32).sum(axis=1).mean())
    (DATA / "teacher.json").write_text(json.dumps({"k": K, "stretch": STRETCH, "mass": mass}))
    print(f"the top {K} hold {mass:.1%} of the teacher's probability on average")


if __name__ == "__main__":
    main()
