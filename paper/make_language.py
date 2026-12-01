"""
Write the language section's tables, figure and quoted numbers from the files the training and the
GPU experiments produced, so no number in that section is typed by hand either.

    python make_language.py    # reads ../demos/public/language/ and results/, writes generated/ and figures/

results/ keeps the small outputs of what does not run in the repository's tests: the sweeps and the
compression runs (scripts/gpt/sweep.py, compress.py), the PyTorch replica and its gradient check
(scripts/gpt/replica.py), the training logs, and the teacher's size.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent / "demos" / "public" / "language"
RES = HERE / "results"
OUT = HERE / "generated"
FIG = HERE / "figures"

sys.path.insert(0, str(HERE.parent / "scripts"))
import train_bigram, train_mlp, train_rnn


def load(path):
    return json.loads(Path(path).read_text())


def sweep(name):
    return load(RES / "sweep" / f"{name}.json")


def bits(name):
    return sweep(name)["bits_per_char"]


def millions(n):
    return f"{n / 1e6:.1f}M"


def table(spec, header, rows, caption, label):
    return "\n".join([
        "\\begin{table}[H]",
        "\\centering",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
    ]) + "\n"


def tokens_seen():
    """How many next tokens each model was trained on: steps times what one step reads."""
    log = {arch: load(PAGE / f"{arch}-fineweb-tokens-log.json") for arch in ("bigram", "transformer")}
    return {"bigram": (log["bigram"][-1]["step"] + 1) * train_bigram.BATCH,
            "mlp": train_mlp.STEPS * train_mlp.BATCH,
            "rnn": train_rnn.STEPS * train_rnn.BATCH * train_rnn.T,
            "transformer": log["transformer"][-1]["tokens"]}


def ladder():
    res, seen = load(PAGE / "results.json"), tokens_seen()
    reads = {"bigram": "the last token", "mlp": "64 tokens, side by side",
             "rnn": "64 tokens, one state", "transformer": "64 tokens, attention"}
    names = {"bigram": "bigram", "mlp": "window MLP", "rnn": "Elman RNN", "transformer": "transformer"}
    rows = []
    for arch in ("bigram", "mlp", "rnn", "transformer"):
        r = res[f"{arch}-fineweb-tokens"]
        rows.append(f"{names[arch]} & {reads[arch]} & {millions(r['parameters'])} & {millions(seen[arch])} & "
                    f"{r['bits_per_char']:.3f} \\\\")
    return table("@{}llrrr@{}", "model & reads & parameters & tokens seen & bits / character", rows,
                 f"The four models of the page on {res['positions']:,} held-out positions of FineWeb-Edu, "
                 "with the weights the page downloads (float16). A uniform guess over the 41 characters "
                 f"would cost {res['uniform_bits']:.2f} bits per character. Tokens seen: the next tokens each was "
                 "trained on; the transformer also learnt from the teacher's distributions.", "tab:ladder")


def stages():
    def group(title, items):
        rows = [f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        for name, change in items:
            rows.append(f"\\quad {change} & {bits(name):.4f} \\\\")
        return rows

    def half(rows):
        return ["\\begin{minipage}[t]{0.49\\linewidth}", "\\centering", "\\begin{tabular}[t]{@{}lr@{}}",
                "\\toprule", "run & bits / char \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
                "\\end{minipage}"]

    left = (group("1. batch and learning rate", [
                ("s1-b32-lr1e-3", "32, $\\alpha = 10^{-3}$ (first)"),
                ("s1-b32-lr2e-3", "32, $\\alpha = 2\\cdot10^{-3}$"),
                ("s1-b32-lr4e-3", "32, $\\alpha = 4\\cdot10^{-3}$"),
                ("s1-b128-lr1e-3", "128, $\\alpha = 10^{-3}$"),
                ("s1-b128-lr4e-3", "128, $\\alpha = 4\\cdot10^{-3}$"),
                ("s1-b128-lr8e-3", "128, $\\alpha = 8\\cdot10^{-3}$"),
                ("s1-b512-lr8e-3", "512, $\\alpha = 8\\cdot10^{-3}$"),
            ])
            + group("2. schedule", [
                ("s2-linear", "linear decay"),
                ("s2-cosine", "cosine"),
                ("s2-wsd", "hold, then decay"),
                ("s2-warmup1000", "linear, 1,000 warmup"),
                ("s2-clip1", "linear, clipped"),
                ("s2-clip1-lr1e-2", "clipped, $\\alpha = 10^{-2}$"),
            ])
            + group("3. weight $s$ of the teacher", [
                ("s3-soft0", "0, text only"),
                ("s3-soft0.3", "0.3"),
                ("s3-soft0.5", "0.5"),
                ("s3-soft0.7", "0.7"),
                ("s2-wsd", "1, teacher only"),
            ]))
    right = (group("4. shape", [
                 ("s4-gelu", "GELU"),
                 ("s4-heads4", "4 heads"),
                 ("s4-decay0.1", "weight decay 0.1"),
                 ("s4-320x4", f"320 wide, 4 blocks ({millions(sweep('s4-320x4')['parameters'])})"),
                 ("s4-384x3", f"384 wide, 3 blocks ({millions(sweep('s4-384x3')['parameters'])})"),
                 ("s4-192x10", f"192 wide, 10 blocks ({millions(sweep('s4-192x10')['parameters'])})"),
             ])
             + group("5. tokens", [
                 ("s5-tokens41M", millions(sweep('s5-tokens41M')['config']['tokens'])),
                 ("s3-soft0.7", millions(sweep('s3-soft0.7')['config']['tokens'])),
                 ("s5-tokens164M", millions(sweep('s5-tokens164M')['config']['tokens'])),
                 ("s5-tokens328M", millions(sweep('s5-tokens328M')['config']['tokens'])),
             ])
             + group("6. seed 1", [
                 ("s6-base-seed1", "settings of stage 4"),
                 ("s6-gelu-seed1", "GELU"),
             ]))
    return "\n".join([
        "\\begin{table}[H]",
        "\\small",
        *half(left), "\\hfill", *half(right),
        "\\caption{The settings tried in PyTorch on the GPU, each stage starting from the best of the one "
        "before (batch, then learning rate, in stage 1). Every run starts from the engine's own initial "
        "weights, reads the same stretch of FineWeb-Edu, and is scored on the same 1,024 held-out windows. "
        "Unless the row says otherwise: width 256, 6 blocks, 8 heads, ReLU, 5.8M parameters, batch 128, "
        "$\\alpha = 6\\cdot10^{-3}$, 81.9M tokens, and $s = 1$ (the teacher only) in stages 1 and 2, "
        "$s = 0.7$ from stage 3 on.}",
        "\\label{tab:sweep}",
        "\\end{table}",
    ]) + "\n"


def compute():
    rows = [f"final run & {millions(sweep('s5-tokens164M')['parameters'])} & "
            f"{millions(sweep('s5-tokens164M')['config']['tokens'])} & {bits('s5-tokens164M'):.3f} & & & & \\\\"]
    for name in ("s7-384x6-lr0.004", "s7b-512x8-lr0.001", "s7b-768x8-lr0.001"):
        s, c = sweep(name), load(RES / "sweep" / f"compress-svd-{name}.json")
        rows.append(f"{c['c']} wide, {c['layers']} blocks & {millions(s['parameters'])} & {millions(s['config']['tokens'])} & "
                    f"{s['bits_per_char']:.3f} & {c['rank']} & {c['factored']:.3f} & {c['retrained_16384000']:.3f} & "
                    f"{c['retrained_81920000']:.3f} \\\\")
    size = millions(sweep('s5-tokens164M')['parameters'])
    header = (f"& \\multicolumn{{3}}{{c}}{{trained}} & \\multicolumn{{4}}{{c}}{{factored to {size}}} \\\\\n"
              "\\cmidrule(lr){2-4} \\cmidrule(l){5-8}\n"
              "model & parameters & tokens & bits / char & rank & as is & +16.4M & +81.9M")
    return table("@{}lrrrrrrr@{}", header, rows,
                 "Larger transformers trained with the compute of the final run (left), and the same models "
                 "factored down to the final run's size (right): the rank of the factors, and the bits per "
                 "character right after factoring and after training on 16.4M and 81.9M more tokens.",
                 "tab:compute")


def quantize():
    q = load(RES / "sweep" / "compress-quantize-transformer-fineweb-student-f32.json")
    rows = [f"{k} & {v['megabytes']:.1f} & {v['bits_per_char']:.4f} \\\\" for k, v in q.items()]
    return table("@{}lrr@{}", "weights & MB & bits / character", rows,
                 "The page's transformer with every matrix rounded: float16, int8 with one scale per "
                 "column, int4 with one scale per 32 rows of a column.", "tab:quantize")


def replicas():
    r = load(RES / "replicas.json")
    names = [("mnist-mlp", "MNIST MLP", "test accuracy (\\%)"), ("mnist-cnn", "MNIST CNN", "test accuracy (\\%)"),
             ("bigram", "bigram", "bits / character"), ("mlp", "window MLP", "bits / character"),
             ("rnn", "RNN", "bits / character"), ("transformer", "transformer, text only", "bits / character")]
    rows = []
    for key, name, measure in names:
        a, b = r[key]["gradopsy"], r[key]["pytorch"]
        if key.startswith("mnist"):
            a, b = 100 * a, 100 * b
            rows.append(f"{name} & {measure} & {a:.2f} & {b:.2f} \\\\")
        else:
            rows.append(f"{name} & {measure} & {a:.3f} & {b:.3f} \\\\")
    return table("@{}llrr@{}", "model & measure & Gradopsy & PyTorch", rows,
                 "Every model of the website trained twice, by the engine and by PyTorch, from the same "
                 "initial weights, on the same batches, with the same optimiser and schedule, and measured "
                 "the same way: MNIST on its test set (seed 0, the published one), the language models "
                 "as in Table~\\ref{tab:ladder}. The transformer is the one trained on the text alone, "
                 "with the first settings of Table~\\ref{tab:sweep}.", "tab:replicas")


def numbers():
    lang, page = load(RES / "language.json"), load(PAGE / "results.json")
    grad, labels, corpus = load(RES / "gradcheck.json"), load(RES / "teacher-labels.json"), load(RES / "fineweb-bpe.json")
    mine = load(RES / "logs" / "gradopsy-text.json")
    student = load(RES / "logs" / "gradopsy-student.json")
    t = lang["teacher"]
    out = {
        "langStudent": f"{page['transformer-fineweb-tokens']['bits_per_char']:.3f}",
        "langStudentParams": f"{page['transformer-fineweb-tokens']['parameters'] / 1e6:.1f}M",
        "langTextOnly": f"{lang['text_only']['bits_per_char']:.3f}",
        "langTeacher": f"{t['bits_per_char']:.3f}",
        "langTeacherParams": f"{t['parameters'] / 1e6:.0f}M",
        "langTeacherTokens": f"{t['tokens'] / 1e9:.2f}B",
        "langTeacherHours": f"{t['hours']:.0f}",
        "langTeacherWidth": f"{t['width']}",
        "langTeacherLayers": f"{t['layers']}",
        "langTopK": f"{labels['k']}",
        "langTopMass": f"{100 * labels['mass']:.1f}\\%",
        "langLabelled": f"{labels['stretch'] / 1e6:.0f}M",
        "langTrainTokens": f"{corpus['train_tokens'] / 1e9:.2f}B",
        "langValTokens": f"{corpus['val_tokens'] / 1e6:.1f}M",
        "langCharsPerToken": f"{corpus['characters_per_token_val']:.2f}",
        "gradTextDiff": f"{grad['text']['largest_difference']:.1e}",
        "gradTeacherDiff": f"{grad['teacher']['largest_difference']:.1e}",
        "gradTextScale": f"{grad['text']['largest_gradient']:.2f}",
        "textOnlyTokens": millions(mine[-1]["tokens"]),
        "studentTokens": f"{student[-1]['tokens'] / 1e6:.0f}M",
        "studentSteps": f"{student[-1]['step']:,}",
        "sweepSeedNoise": f"{abs(bits('s6-base-seed1') - bits('s3-soft0.7')):.3f}",
        "sweepFirst": f"{bits('s1-b32-lr1e-3'):.3f}",
        "sweepBestLr": f"{bits('s1-b32-lr4e-3'):.3f}",
        "sweepTextOnly": f"{bits('s3-soft0'):.3f}",
        "sweepTeacherOnly": f"{bits('s2-wsd'):.3f}",
        "sweepMixed": f"{bits('s3-soft0.7'):.3f}",
        "sweepGeluGain": f"{bits('s3-soft0.7') - bits('s4-gelu'):.3f}",
        "sweepGeluGainSeed": f"{bits('s6-base-seed1') - bits('s6-gelu-seed1'):.3f}",
        "mlpTokens": millions(tokens_seen()["mlp"]),
        "bigramTokens": millions(tokens_seen()["bigram"]),
        "rnnTokens": millions(tokens_seen()["rnn"]),
        "sweepFinal": f"{bits('s5-tokens164M'):.3f}",
        "sweepFinalPerParam": f"{sweep('s5-tokens164M')['config']['tokens'] / sweep('s5-tokens164M')['parameters']:.0f}",
        "engineFinal": f"{load(RES / "sweep" / "compress-quantize-transformer-fineweb-student-f32.json")['float32']['bits_per_char']:.3f}",
        "intFourCost": f"{load(RES / 'sweep' / 'compress-quantize-transformer-fineweb-student-f32.json')['int4']['bits_per_char'] - load(RES / 'sweep' / 'compress-quantize-transformer-fineweb-student-f32.json')['float32']['bits_per_char']:.3f}",
        "replicaMaxGap": f"{max(abs(round(v['gradopsy'], 3) - round(v['pytorch'], 3)) for k, v in load(RES / 'replicas.json').items() if not k.startswith('mnist')):.3f}",
        "bestCompressed": f"{min(load(f)['retrained_81920000'] for f in (RES / 'sweep').glob('compress-svd-*.json')):.3f}",
    }
    lines = []
    for k, v in out.items():
        # \gradTextDiff: 1.7e-16 -> 1.7\times10^{-16}
        if "e-" in v:
            m, e = v.split("e-")
            v = f"{m}\\times10^{{-{int(e)}}}"
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def replica_figure():
    mine, torch_ = load(RES / "logs" / "gradopsy-text.json"), load(RES / "logs" / "replica-text.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot([e["tokens"] / 1e6 for e in torch_], [e["bits_per_char"] for e in torch_], color="0.6", lw=3, label="PyTorch, GPU")
    ax.plot([e["tokens"] / 1e6 for e in mine], [e["bits_per_char"] for e in mine], color="k", lw=1, label="Gradopsy, CPU")
    ax.set_xlabel("tokens read (millions)")
    ax.set_ylabel("bits per character")
    ax.set_ylim(1.5, 2.2)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "replica.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "language-ladder.tex").write_text(ladder())
    (OUT / "language-sweep.tex").write_text(stages())
    (OUT / "language-compute.tex").write_text(compute())
    (OUT / "language-quantize.tex").write_text(quantize())
    if (RES / "replicas.json").exists():
        (OUT / "replicas.tex").write_text(replicas())
    (OUT / "language-numbers.tex").write_text(numbers())
    replica_figure()
    for f in sorted(OUT.glob("language-*.tex")):
        print(f.read_text())
