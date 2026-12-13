"""Does an indirect speech act make the intended reply as predictable as a direct one?

Analysis plan (fixed before any model was run):
  preference = surprisal(distractor reply) - surprisal(target reply), in bits.
  Positive means the model favours the reply that fits the speaker's intent.
  Primary comparison: preference(direct) - preference(indirect), paired by item.
  The control condition shows how often the target wins with no relevant cue.
  Robustness: repeat on items whose target shares no word with either utterance.
"""
import gc
import math
import re

import numpy as np
import pandas as pd
import plotly.express as px
import torch
from scipy.stats import wilcoxon
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

MODELS = {
    "distilgpt2": ("distilgpt2", "causal"),
    "gpt2-medium": ("gpt2-medium", "causal"),
    "mBERT": ("bert-base-multilingual-cased", "masked"),
    "XLM-R": ("xlm-roberta-base", "masked"),
}
CONDITIONS = ["direct", "indirect", "control"]
STOP = set("a an the and or to of in on at it its is was i you he she her his my your me we they them that this for with "
           "up out off be am are will do does not no so says say as by from have has had can could would".split())


def prefix_for(row, condition):
    return f'{row.scene} Maya says, "{row[condition]}" Jordan'


def surprisal(model, tok, kind, prefix, reply):
    """Total bits for the reply, given the prefix."""
    start = len(prefix)
    enc = tok(prefix + " " + reply, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids = enc.input_ids[0]
    positions = [i for i, (a, b) in enumerate(offsets) if b > start and b > a]
    if kind == "causal":
        with torch.no_grad():
            logp = torch.log_softmax(model(**enc).logits[0], -1)
        return -sum(logp[i - 1, ids[i]].item() for i in positions) / math.log(2)
    # masked models: hide one reply token at a time (pseudo-log-likelihood)
    batch = ids.repeat(len(positions), 1)
    for row, i in enumerate(positions):
        batch[row, i] = tok.mask_token_id
    with torch.no_grad():
        logits = model(input_ids=batch, attention_mask=torch.ones_like(batch)).logits
    logp = torch.log_softmax(logits, -1)
    return -sum(logp[row, i, ids[i]].item() for row, i in enumerate(positions)) / math.log(2)


def words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP}


def bootstrap_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    torch.manual_seed(0)
    stim = pd.read_csv("stimuli.csv")
    rows = []
    for name, (hf, kind) in MODELS.items():
        print("running", name, flush=True)
        try:  # prefer a copy already on disk
            hf = snapshot_download(hf, local_files_only=True)
        except Exception:
            pass
        tok = AutoTokenizer.from_pretrained(hf)
        cls = AutoModelForCausalLM if kind == "causal" else AutoModelForMaskedLM
        model = cls.from_pretrained(hf).eval()
        for _, r in stim.iterrows():
            for c in CONDITIONS:
                p = prefix_for(r, c)
                t = surprisal(model, tok, kind, p, r.target)
                d = surprisal(model, tok, kind, p, r.distractor)
                rows.append((name, r["item"], r.act, c, t, d, d - t))
        del model
        gc.collect()
    res = pd.DataFrame(rows, columns=["model", "item", "act", "condition", "target_bits", "distractor_bits", "preference"])
    res.to_csv("results.csv", index=False)

    no_overlap = [r["item"] for _, r in stim.iterrows()
                  if not words(r.target) & (words(r.direct) | words(r.indirect))]
    summary = []
    for name in MODELS:
        for subset, items in [("all", list(stim["item"])), ("no word overlap", no_overlap)]:
            m = res[(res.model == name) & res["item"].isin(items)]
            pref = m.pivot(index="item", columns="condition", values="preference")
            bits = m.pivot(index="item", columns="condition", values="target_bits")
            diff = (pref.direct - pref.indirect).values
            lo, hi = bootstrap_ci(diff)
            summary.append({
                "model": name, "items": subset, "n": len(pref),
                **{f"acc_{c}": (pref[c] > 0).mean() for c in CONDITIONS},
                **{f"pref_{c}": pref[c].mean() for c in CONDITIONS},
                **{f"target_bits_{c}": bits[c].mean() for c in CONDITIONS},
                "direct_minus_indirect": diff.mean(), "ci_low": lo, "ci_high": hi,
                "p_direct_vs_indirect": wilcoxon(diff).pvalue,
                "p_indirect_vs_control": wilcoxon(pref.indirect - pref.control).pvalue,
            })
    out = pd.DataFrame(summary)
    out.to_csv("summary.csv", index=False)
    print(out.round(4).T.to_string())

    colors = {"direct": "#7a3a34", "indirect": "#eda23e", "control": "#b5cca4"}
    main_rows = out[out["items"] == "all"]

    def long(prefix):
        return main_rows.melt("model", [f"{prefix}_{c}" for c in CONDITIONS], "condition", "value").assign(
            condition=lambda d: d.condition.str.replace(prefix + "_", ""))

    def save(fig, path):
        fig.update_layout(template="plotly_white", width=900, height=480, title_x=0.5,
                          legend=dict(orientation="h", y=-0.18, title_text=""))
        fig.write_html(path, include_plotlyjs="cdn")

    fig = px.bar(long("acc"), x="model", y="value", color="condition", barmode="group",
                 color_discrete_map=colors, title="How often the fitting reply beats the other one",
                 labels={"value": "Proportion of items", "model": ""})
    fig.add_hline(y=0.5, line_dash="dash", line_color="#888")
    fig.update_yaxes(range=[0, 1])
    save(fig, "assets/accuracy_plot.html")

    fig = px.bar(long("pref"), x="model", y="value", color="condition", barmode="group",
                 color_discrete_map=colors, title="Mean preference for the fitting reply",
                 labels={"value": "Preference (bits)", "model": ""})
    save(fig, "assets/preference_plot.html")

    diffs = res[res.condition != "control"].pivot(index=["model", "item"], columns="condition", values="preference")
    diffs = (diffs.direct - diffs.indirect).rename("diff").reset_index()
    fig = px.box(diffs, x="model", y="diff", points="all", title="Direct minus indirect, item by item",
                 labels={"diff": "Difference in preference (bits)", "model": ""},
                 category_orders={"model": list(MODELS)})
    fig.update_traces(marker_color="#7a3a34")
    fig.add_hline(y=0, line_dash="dash", line_color="#888")
    save(fig, "assets/difference_plot.html")


if __name__ == "__main__":
    main()
