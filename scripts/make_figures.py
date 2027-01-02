"""Draw the charts of the README from the tables in results/tables.

    python scripts/make_figures.py

The figures with photos are not made here, because most of the photos are private.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
TABLES, OUT = ROOT / "results/tables", ROOT / "visuals"
INK, GREY, LINE, PAPER = "#16181C", "#5B6470", "#DAD7CF", "#FBFAF7"
YELLOW, LIGHT, MODERATE, SEVERE, PINK = "#F2C200", "#F7E08A", "#E8A93A", "#B4562F", "#E3B7AE"
GRADES = ["light", "moderate", "severe"]
KEPT, FIRST = "1. simple model (kept)", "first version (two blocks trained)"
NAMES = {"C": "C, generated scenes", "B": "B, real roads", "B+C": "B+C, both", "B+B": "B+B, two real roads",
         "C3": "C3, crash-like places", "A": "A, laboratory photos", "": "CLIP, not trained"}

plt.rcParams.update({"font.family": ["Inter", "Arial", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True})


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    print("visuals/" + name)


def title(ax, text, note=None):
    ax.set_title(text, loc="left", fontsize=17, fontweight="bold", pad=34 if note else 14)
    if note:
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=12.5, color=GREY, va="bottom")


def data_counts():
    d = pd.read_csv(TABLES / "data_counts.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    left = np.zeros(3)
    for grade, color in zip(GRADES, (LIGHT, MODERATE, SEVERE)):
        ax.barh(range(3), d[grade], left=left + 0, color=color, edgecolor=PAPER, linewidth=3, height=.62, label=grade)
        for y, (start, n) in enumerate(zip(left, d[grade])):
            ax.text(start + n / 2, y, n, ha="center", va="center", fontweight="bold", color="white" if color == SEVERE else INK)
        left += d[grade].to_numpy()
    for y, (total, photos) in enumerate(zip(left, d["photos"])):
        ax.text(total + 4, y, f"{total:.0f} cars" + (f", {photos} photos" if photos != total else ""), va="center", color=GREY)
    ax.set_yticks(range(3), ["Test\nreal crashes, at the scene", "Validation\nreal crashes, after towing", "Training\nlaboratory crash tests"], fontsize=12.5)
    ax.set_xticks([]); ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.set_xlim(0, 300)
    ax.legend(ncols=3, frameon=False, loc="lower right", bbox_to_anchor=(1, -.02), handlelength=1, handleheight=1)
    title(ax, "How many cars there are in each grade")
    save(fig, "data_counts.png")


def attempts():
    d = pd.read_csv(TABLES / "validation_results.csv").fillna({"set": ""})
    rows = [("First version: two blocks trained", FIRST), ("Larger cars in the picture", "larger cars (large)"), ("1. Simple model", KEPT),
            ("2. Teaching the order of the grades", "2. order of the grades"), ("3. Larger model, DINOv2-base", "3. DINOv2-base")]
    values = [d[(d["model"] == m) & d["set"].isin(["B", "C", "B+C"])]["macro_f1"].mean() for _, m in rows]
    rows.append(("CLIP, not trained (one score)", None)); values.append(d[d["set"] == ""]["macro_f1"].iloc[0])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.barh(range(6), values, color=["#8A919B", "#8A919B", YELLOW, "#8A919B", "#8A919B", INK], height=.62)
    for y, v in enumerate(values):
        ax.text(v + .006, y, f"{v:.3f}" + ("   kept" if y == 2 else ""), va="center", fontweight="bold" if y == 2 else "normal")
    ax.axvline(1 / 3, color=GREY, ls=(0, (4, 4)), lw=1.4); ax.text(1 / 3, 5.62, "guessing", ha="center", va="top", fontsize=11.5, color=GREY)
    ax.set_yticks(range(6), [name for name, _ in rows]); ax.invert_yaxis(); ax.set_xlim(0, .68); ax.set_xticks([])
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    title(ax, "Training less worked better", "Macro-F1 on the 98 validation photos, average of the sets B, C and B+C")
    save(fig, "model_attempts.png")


def test_scores():
    d = pd.read_csv(TABLES / "test_results.csv").fillna({"set": ""})
    d = d[(d["model"] == KEPT) | (d["set"] == "")].set_index("set").loc[["C", "B", "B+B", "B+C", "C3", "A", ""]]
    fig, ax = plt.subplots(figsize=(11, 5))
    for y, (name, r) in enumerate(d.iterrows()):
        main = name in "BC" and name != ""
        ax.plot([r["low"], r["high"]], [y, y], color=INK if main else "#A3A9B2", lw=3.4, solid_capstyle="round", zorder=2)
        ax.scatter(r["macro_f1"], y, s=190, color=YELLOW if main else "#A3A9B2", edgecolor=INK if main else PAPER, linewidth=2, zorder=3)
        ax.text(.745, y, f"{r['macro_f1']:.3f}", va="center", fontweight="bold" if main else "normal", fontsize=14)
    ax.axvline(1 / 3, color=GREY, ls=(0, (4, 4)), lw=1.4, zorder=1); ax.text(.338, 5.5, "guessing", fontsize=11.5, color=GREY, va="center")
    ax.set_yticks(range(7), [NAMES[n] for n in d.index]); ax.invert_yaxis(); ax.set_xlim(.28, .8); ax.set_xticks([.3, .4, .5, .6, .7])
    for label in ax.get_yticklabels()[:2]: label.set_fontweight("bold")
    ax.grid(axis="x", color=LINE); ax.set_axisbelow(True); ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.set_xlabel("macro-F1")
    title(ax, "71 real crashes: every set beats guessing, and none is clearly the best", "Dot: the score. Line: its 95% interval, from drawing the cars again 10,000 times")
    save(fig, "test_scores.png")


def differences():
    d = pd.read_csv(TABLES / "test_comparisons.csv")
    d = d[d["model"] == KEPT]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for y, r in enumerate(d.itertuples()):
        ax.plot([r.low, r.high], [y, y], color=INK if y == 0 else "#A3A9B2", lw=3.4, solid_capstyle="round")
        ax.scatter(r.difference, y, s=190, color=YELLOW if y == 0 else "#A3A9B2", edgecolor=INK if y == 0 else PAPER, linewidth=2, zorder=3)
        ax.text(.235, y, f"{r.difference:+.3f}".replace("-0.000", "0.000").replace("-", "\N{MINUS SIGN}"), va="center", fontweight="bold" if y == 0 else "normal", fontsize=14)
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_yticks(range(len(d)), [c + ("  (main)" if i == 0 else "") for i, c in enumerate(d["comparison"])]); ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis(); ax.set_xlim(-.22, .29); ax.set_xticks([-.2, -.1, 0, .1, .2]); ax.grid(axis="x", color=LINE); ax.set_axisbelow(True)
    ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.set_xlabel("difference in macro-F1")
    title(ax, "Every interval includes zero, so there is no clear difference", "Test, 71 real crashes. Right of zero: the first set is better")
    save(fig, "test_differences.png")


def confusion():
    d = pd.read_csv(TABLES / "test_confusion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, name in zip(axes, "BC"):
        t = d[d["set"] == name][[f"answered_{g}" for g in GRADES]].to_numpy()
        for i in range(3):
            for j in range(3):
                color = YELLOW if i == j else PINK if t[i, j] >= 7 else "#ECEAE4"
                ax.add_patch(plt.Rectangle((j - .47, i - .47), .94, .94, color=color, lw=0))
                ax.text(j, i, t[i, j], ha="center", va="center", fontsize=20, fontweight="bold")
        ax.set_xlim(-.5, 2.5); ax.set_ylim(2.5, -.5); ax.set_aspect("equal"); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
        ax.set_xticks(range(3), GRADES); ax.set_yticks(range(3), [f"{g} ({n})" for g, n in zip(GRADES, t.sum(1))])
        ax.tick_params(length=0, colors=INK); ax.spines[:].set_visible(False); ax.set_xlabel("answer of the model"); ax.set_ylabel("measured grade")
        ax.set_title(f"Trained on {NAMES[name]}", fontsize=15, fontweight="bold", pad=14)
    fig.tight_layout(w_pad=4)
    save(fig, "test_confusion.png")


def validation_and_test():
    v = pd.read_csv(TABLES / "validation_results.csv").fillna({"set": ""}); t = pd.read_csv(TABLES / "test_results.csv").fillna({"set": ""})
    v, t = (x[x["model"] == KEPT].set_index("set")["macro_f1"] for x in (v, t))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    right = {"C": 0, "B": .002, "B+B": .0125, "B+C": -.0065, "C3": .004, "A": -.005}
    left = {"B": 0, "B+B": .002, "B+C": .0005, "C": -.001, "C3": -.0075, "A": 0}
    for name in ("A", "C3", "B+B", "B+C", "B", "C"):
        main = name in "BC"
        ax.plot([0, 1], [v[name], t[name]], color={"B": INK, "C": YELLOW}.get(name, "#C3C7CD"), lw=4.5 if main else 2.2, marker="o", markersize=11 if main else 7, markeredgecolor=INK if main else PAPER, zorder=3 if main else 2)
        style = dict(va="center", fontweight="bold" if main else "normal", fontsize=14 if main else 12, color=INK if main else GREY)
        ax.text(-.04, v[name] + left[name], f"{name}  {v[name]:.3f}", ha="right", **style); ax.text(1.04, t[name] + right[name], f"{t[name]:.3f}  {name}", ha="left", **style)
    ax.set_xlim(-.42, 1.42); ax.set_ylim(.465, .63); ax.set_xticks([0, 1], ["Validation\n98 photos", "Test\n71 photos"], fontsize=13); ax.set_yticks([])
    ax.spines[:].set_visible(False); ax.tick_params(length=0, colors=INK)
    title(ax, "The lead of B on validation did not repeat on the test", "Macro-F1 of the same models on two sets of real crashes")
    save(fig, "validation_and_test.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (data_counts, attempts, test_scores, differences, confusion, validation_and_test):
        draw()
