"""
Gradio demo: paste an Arabic financial headline, see how the two routes read it.

    pip install -r requirements.txt
    python app.py            # opens http://127.0.0.1:7860

The first run downloads three models (~1.2 GB). EGXSENT_DRY=1 python app.py runs with fake scores.
"""
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from egxsent import Router, agreement_table, summarise  # noqa: E402

router = Router()
EXAMPLES = pd.read_csv(Path(__file__).parent / "examples" / "sample_headlines.csv", encoding="utf-8-sig").text.tolist()


def fmt(p: float) -> str:
    return f"{p:+.2f}"


def one(text: str):
    if not text or not text.strip():
        return "Paste an Arabic headline first.", None
    r = router.score([text]).iloc[0]
    verdict = "✅ The routes agree" if r.agree else "⚠️ The routes disagree"
    md = (
        f"### {verdict}\n\n"
        f"**Translation (opus-mt-ar-en):** {r.text_en}\n\n"
        f"| Route | Model | Label | Score |\n|---|---|---|---|\n"
        f"| A, native | CAMeLBERT-DA | {r.label_A} | {fmt(r.score_A)} |\n"
        f"| B, translated | opus-mt → FinBERT | {r.label_B} | {fmt(r.score_B)} |\n"
        f"| M, mix | mean of A and B | – | {fmt(r.score_M)} |\n\n"
        "Score = P(positive) − P(negative), from −1 to +1."
    )
    probs = pd.DataFrame({
        "class": ["positive", "negative", "neutral"] * 2,
        "route": ["A, native"] * 3 + ["B, translated"] * 3,
        "probability": [r.A_pos, r.A_neg, r.A_neu, r.B_pos, r.B_neg, r.B_neu],
    })
    return md, probs


def batch(file):
    if file is None:
        return "Upload a CSV with a `text` column.", None, None
    df = pd.read_csv(file.name if hasattr(file, "name") else file, encoding="utf-8-sig")
    if "text" not in df.columns:
        return "The CSV needs a column named `text`.", None, None
    scored = router.score(df.text.astype(str).tolist())
    s = summarise(scored)
    md = (f"**{s['n']} headlines** · same label {s['agreement']:.1%} · Cohen's κ {s['kappa']:.2f} · "
          f"score correlation {s['corr_scores']:.2f} · neutral A {s['share_neutral_A']:.0%} vs B {s['share_neutral_B']:.0%}")
    tab = (agreement_table(list(scored.label_A), list(scored.label_B)) * 100).round(1).reset_index()
    out = Path("scored.csv")
    scored.to_csv(out, index=False, encoding="utf-8-sig")
    return md, tab, str(out)


with gr.Blocks(title="Arabic vs translated sentiment") as demo:
    gr.Markdown(
        "# Does language matter?\n"
        "Read an Arabic financial headline two ways: **natively** with an Arabic model, or "
        "**translated to English** and read by FinBERT. Part of my bachelor thesis on the Egyptian Exchange (EGX)."
    )
    with gr.Tab("One headline"):
        inp = gr.Textbox(label="Arabic headline", lines=3, rtl=True)
        gr.Examples(EXAMPLES, inputs=inp)
        btn = gr.Button("Read it both ways", variant="primary")
        out_md = gr.Markdown()
        out_plot = gr.BarPlot(x="class", y="probability", color="route", title="Class probabilities by route",
                              y_lim=[0, 1])
        btn.click(one, inp, [out_md, out_plot])
    with gr.Tab("Batch (CSV)"):
        f = gr.File(label="CSV with a `text` column", file_types=[".csv"])
        b2 = gr.Button("Score all", variant="primary")
        s_md = gr.Markdown()
        s_tab = gr.Dataframe(label="Share of headlines (%), route A label (rows) × route B label (columns)")
        s_file = gr.File(label="Scored CSV")
        b2.click(batch, f, [s_md, s_tab, s_file])
    with gr.Tab("Thesis results"):
        gr.Markdown(open(Path(__file__).parent / "results" / "summary.md", encoding="utf-8").read())

if __name__ == "__main__":
    demo.launch()
