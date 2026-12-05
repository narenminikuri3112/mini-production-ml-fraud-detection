"""Generates a clean vector-style End-to-End Production ML System Architecture diagram."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHARTS_DIR


def _box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor, title_color="#0F172A"):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * 0.68,
        title,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.0,
        color="#334155",
        zorder=4,
        linespacing=1.25,
    )


def _arrow(ax, x1, y1, x2, y2, label="", label_offset=(0.0, 0.02), color="#475569", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linewidth=1.35,
        linestyle=ls,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=6.7,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )


def draw_system_architecture() -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background Zone Swimlanes with generous channel gap between top (0.56..0.97) and bottom (0.04..0.46)
    zones = [
        (0.01, 0.56, 0.455, 0.41, "PHASE 1-2: OFFLINE TRAINING & LEAK-FREE PIPELINE", "#EFF6FF", "#93C5FD"),
        (0.495, 0.56, 0.495, 0.41, "PHASE 3: ONLINE FASTAPI SERVING & FALLBACK LAYER", "#F0FDF4", "#86EFAC"),
        (0.01, 0.04, 0.98, 0.43, "PHASE 4: EMPIRICAL PROFILING, DRIFT MONITORING & RETRAINING LOOP", "#FFFBEB", "#FCD34D"),
    ]
    for zx, zy, zw, zh, zlabel, zfc, zec in zones:
        bg = FancyBboxPatch(
            (zx, zy),
            zw,
            zh,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.2,
            linestyle="--",
            edgecolor=zec,
            facecolor=zfc,
            zorder=1,
        )
        ax.add_patch(bg)
        ax.text(
            zx + 0.015,
            zy + zh - 0.032,
            zlabel,
            ha="left",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#1E3A8A" if "OFFLINE" in zlabel else ("#166534" if "SERVING" in zlabel else "#92400E"),
            zorder=2,
        )

    # Phase 1-2 Boxes
    _box(
        ax, 0.025, 0.73, 0.19, 0.16,
        "Data Ingestion & Audit",
        "ULB Fraud (284.8k txns)\nDedup + Temporal 60/20/20",
        "#FFFFFF", "#2563EB",
    )
    _box(
        ax, 0.25, 0.73, 0.20, 0.16,
        "Leak-Free ML Pipeline",
        "Row-wise FE + Train Imputer\nCost-Weighted LightGBM",
        "#FFFFFF", "#2563EB",
    )
    _box(
        ax, 0.115, 0.585, 0.28, 0.095,
        "Serialized Artifact Registry",
        "fraud_pipeline.joblib + metadata.json (SHA-256)",
        "#DBEAFE", "#1D4ED8",
    )

    # Phase 3 Boxes
    _box(
        ax, 0.515, 0.73, 0.205, 0.16,
        "FastAPI + Pydantic v2",
        "/health  /predict  /predict/batch\nStrict Schema & NaN/Bound Guard",
        "#FFFFFF", "#16A34A",
    )
    _box(
        ax, 0.76, 0.75, 0.215, 0.14,
        "Primary ML Scorer",
        "Warm Single-Thread LightGBM\nIn-Memory Artifact (<5 ms)",
        "#DCFCE7", "#15803D",
    )
    _box(
        ax, 0.76, 0.585, 0.215, 0.12,
        "Heuristic Fallback Engine",
        "Zero-Dep PCA Rule Scorer\nAuto-Degrade on Model Fault",
        "#FEF2F2", "#DC2626", title_color="#991B1B",
    )

    # Phase 4 Boxes
    _box(
        ax, 0.035, 0.20, 0.205, 0.175,
        "Runtime Telemetry (/metrics)",
        "p50 / p95 / p99 Latency\n422 Validation & Fallback Rate",
        "#FFFFFF", "#D97706",
    )
    _box(
        ax, 0.285, 0.20, 0.215, 0.175,
        "Data & Score Drift Engine",
        "PSI (Warn>=0.10, Crit>=0.25)\n2-Sample KS Test (p<0.01)",
        "#FFFFFF", "#D97706",
    )
    _box(
        ax, 0.545, 0.20, 0.205, 0.175,
        "Delayed Label Feedback",
        "Chargeback Reconciliation\nT+7 / T+30 Rolling PR-AUC",
        "#FFFFFF", "#D97706",
    )
    _box(
        ax, 0.79, 0.20, 0.18, 0.175,
        "Retrain & Shadow Gate",
        "Auto-Retrain Trigger\nShadow Eval -> Canary Swap",
        "#FEF3C7", "#B45309",
    )

    # Bottom SLA strip (note: avoid raw '$' pairs so matplotlib never parses as mathtext)
    ax.text(
        0.50,
        0.095,
        "Operational Guardrails:  SLA p95 < 50 ms  |  Zero-Downtime Fallback  |  Strict Temporal Validation  |  Cost Matrix: USD 150 FN / USD 10 FP",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#78350F",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FEF9C3", edgecolor="#F59E0B", linewidth=1.0),
        zorder=4,
    )

    # Phase 1-2 & 3 Arrows
    _arrow(ax, 0.215, 0.81, 0.25, 0.81)
    _arrow(ax, 0.35, 0.73, 0.31, 0.68, "Export", label_offset=(0.045, 0.005))
    _arrow(ax, 0.395, 0.635, 0.515, 0.79, "Lifespan Load", label_offset=(0.0, 0.025), color="#1D4ED8")
    _arrow(ax, 0.72, 0.82, 0.76, 0.82, "Valid", label_offset=(0.0, 0.025))
    _arrow(ax, 0.72, 0.74, 0.76, 0.645, "Fault", label_offset=(-0.015, -0.02), color="#DC2626", ls="--")

    # Clean orthogonal corridor arrows between Serving and Phase 4 (zero diagonal clutter!)
    # 1. FastAPI -> Runtime Telemetry via upper corridor y=0.525
    ax.plot([0.615, 0.615, 0.138], [0.73, 0.525, 0.525], color="#B45309", lw=1.45, zorder=5)
    _arrow(ax, 0.138, 0.525, 0.138, 0.378, color="#B45309")
    ax.text(
        0.43,
        0.525,
        "Structured JSON Telemetry & Request Logs",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCD34D", linewidth=0.8),
        zorder=6,
    )

    # Phase 4 horizontal pipeline
    _arrow(ax, 0.24, 0.285, 0.285, 0.285)
    _arrow(ax, 0.50, 0.285, 0.545, 0.285)
    _arrow(ax, 0.75, 0.285, 0.79, 0.285, "Alert", label_offset=(0.0, 0.025))

    # 2. Retrain feedback loop -> Artifact Registry via lower corridor y=0.492
    ax.plot([0.88, 0.88, 0.255], [0.375, 0.492, 0.492], color="#7C2D12", lw=1.35, ls="--", zorder=5)
    _arrow(ax, 0.255, 0.492, 0.255, 0.582, color="#7C2D12", ls="--")
    ax.text(
        0.72,
        0.492,
        "Triggered Retraining & Artifact Promotion",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FDBA74", linewidth=0.8),
        zorder=6,
    )

    out_path = CHARTS_DIR / "system_architecture.png"
    plt.tight_layout(pad=0.15)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = draw_system_architecture()
    print(f"Generated architecture diagram at {p}")
