"""Optimization figures, redrawn from recorded results so a rerun only needs this script."""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STAGES = ("탐지기만", "A 적응형 PCA", "B 규칙 검증", "C agent")
COLORS = ("#9aa3ad", "#7b93b0", "#3a6ea5", "#d1453b")


def _row(stage: str, ms: list[dict]) -> dict:
    fa = [m["total/post_fa_rate"] for m in ms]
    missed = [m["total/missed"] for m in ms]
    return {"stage": stage, "fa_rate": sum(fa) / len(fa), "fa_lo": min(fa), "fa_hi": max(fa),
            "missed": sum(missed) / len(missed), "missed_hi": max(missed), "n": len(ms)}


def stage_table(front: dict, adaptive: dict, rule: dict, agent: list[dict]) -> list[dict]:
    return [_row(STAGES[0], [front]), _row(STAGES[1], [adaptive]), _row(STAGES[2], [rule]),
            _row(STAGES[3], agent)]


def plot_stages(rows: list[dict], path: Path, title: str = "개발 fold 검증 후 오경보율") -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    xs = range(len(rows))
    vals = [r["fa_rate"] * 100 for r in rows]
    err = [[(r["fa_rate"] - r["fa_lo"]) * 100 for r in rows], [(r["fa_hi"] - r["fa_rate"]) * 100 for r in rows]]
    ax.bar(xs, vals, color=COLORS[: len(rows)], width=0.6, yerr=err, capsize=5, ecolor="#1f2933")
    ax.axhline(vals[0], ls="--", lw=1, color="#9aa3ad")
    for x, r, v in zip(xs, rows, vals):
        miss = f"{r['missed']:.0f}" if r["n"] == 1 else f"{r['missed']:.1f} (최대 {r['missed_hi']:.0f})"
        ax.text(x, r["fa_hi"] * 100 + 2, f"{v:.0f}%\n최종 놓친 fault {miss}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(xs), [r["stage"] for r in rows])
    ax.set_ylabel("정상 wafer 중 남은 경보 (%)")
    ax.set_ylim(0, max(vals[0], max(r["fa_hi"] for r in rows) * 100) * 1.35)
    ax.set_title(title, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    if rows[-1]["n"] > 1:
        ax.text(0.99, 0.98, f"C: {rows[-1]['n']}회 반복 평균, 막대 = 최소~최대", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#52606d")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_layers(rule_rows: list[dict], agent_rows: list[dict], path: Path) -> Path:
    """Where verification ended (L1/L2/L3) and with which label, for B and C."""
    labels = ("True", "Uncertain", "False")
    colors = {"True": "#d1453b", "Uncertain": "#d69e2e", "False": "#2f855a"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), dpi=160, sharey=True)
    for ax, (name, rows) in zip(axes, (("B 규칙 검증", rule_rows), ("C agent", agent_rows))):
        c = Counter((r["layer"], r["label"]) for r in rows)
        bottom = [0, 0, 0]
        for lab in labels:
            h = [c[(layer, lab)] for layer in ("L1", "L2", "L3")]
            ax.bar(["L1", "L2", "L3"], h, bottom=bottom, color=colors[lab], label=lab, width=0.6)
            bottom = [b + x for b, x in zip(bottom, h)]
        ax.set_title(name, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("경보 후보 수")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("종료 레이어와 판정", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
