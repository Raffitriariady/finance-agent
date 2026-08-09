"""
generate_figures.py
═══════════════════════════════════════════════════════════════════════════════
Script untuk generate Figure 2 (Pareto Frontier) dan Figure 3 (Ablation Delta)
Sesuai dengan Data Resmi Evaluasi Pinned (PAPER_ICAITECH_FINAL_DRAFT.md)
Paper ICAITech 2026 — Muhammad Raffi Tri Ariady
═══════════════════════════════════════════════════════════════════════════════
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─── DATA RESMI FINAL ────────────────────────────────────────────────────────

# Table II & Table III: 9 Two-Stage Pipelines
pipelines = {
    "P1": {"f1": 0.9076, "latency": 15.21, "category": "Generic VLM"},
    "P2": {"f1": 0.8889, "latency": 3.83,  "category": "Generic VLM"},
    "P3": {"f1": 0.6644, "latency": 13.90, "category": "Generic VLM"},
    "P4": {"f1": 0.9373, "latency": 12.77, "category": "Fine-Tuned VLM"},
    "P5": {"f1": 0.9737, "latency": 2.46,  "category": "Fine-Tuned VLM"},
    "P6": {"f1": 0.7580, "latency": 4.88,  "category": "Fine-Tuned VLM"},
    "P7": {"f1": 0.8793, "latency": 11.75, "category": "Base Ablation VLM"},
    "P8": {"f1": 0.9076, "latency": 2.74,  "category": "Base Ablation VLM"},
    "P9": {"f1": 0.7419, "latency": 2.41,  "category": "Base Ablation VLM"},
}

# Table I: 3 Single-Stage Baselines
single_stage = {
    "SS-FT":   {"f1": 0.9737, "latency": 1.91, "category": "Single-Stage (VLM Only)", "label": "Single-Stage FT (Global Optimum)"},
    "SS-Base": {"f1": 0.8889, "latency": 2.14, "category": "Single-Stage (VLM Only)", "label": "Single-Stage Base"},
}

# Ablation Delta Data (FT - Base) dari Table II
llm_labels   = ["Qwen2.5 14B", "Gemma4 E4B", "Llama3.1 8B"]
total_delta  = [+6.00, +8.87, +17.02]  # total_price FT - Base (percentage points)
items_delta  = [+5.59, +4.48, -20.22]  # menu_items_count FT - Base (percentage points)


# ─── FIGURE 2: Pareto Scatter Plot ────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(10, 6.5))

cat_styles = {
    "Generic VLM":            {"color": "#3498DB", "marker": "o", "label": "Generic Two-Stage (Qwen2.5-VL 7B)"},
    "Fine-Tuned VLM":         {"color": "#2ECC71", "marker": "s", "label": "Fine-Tuned Two-Stage (Qwen3-VL 4B FT)"},
    "Base Ablation VLM":      {"color": "#9B59B6", "marker": "^", "label": "Base Ablation Two-Stage (Qwen3-VL 4B)"},
    "Single-Stage (VLM Only)":{"color": "#E67E22", "marker": "D", "label": "Single-Stage Baseline (VLM Only)"}
}

# 1. Plot Two-Stage Pipelines
for pid, d in pipelines.items():
    style = cat_styles[d["category"]]
    is_p5 = pid == "P5"

    ax2.scatter(
        d["latency"], d["f1"],
        color=("#27AE60" if is_p5 else style["color"]),
        marker=("s" if is_p5 else style["marker"]),
        s=(220 if is_p5 else 120),
        zorder=(6 if is_p5 else 4),
        edgecolors="black" if is_p5 else "white",
        linewidths=1.2 if is_p5 else 0.8,
    )
    
    # Offsets label
    offsets = {
        "P1": (0.25, -0.015), "P2": (0.25, -0.015), "P3": (0.25, -0.015),
        "P4": (0.25, -0.015), "P5": (0.25, -0.022), "P6": (0.25, -0.015),
        "P7": (0.25, -0.015), "P8": (0.25, -0.015), "P9": (0.25, -0.015),
    }
    dx, dy = offsets.get(pid, (0.25, 0.005))
    ax2.annotate(
        f"{pid} ({d['f1']:.4f})",
        xy=(d["latency"], d["f1"]),
        xytext=(d["latency"] + dx, d["f1"] + dy),
        fontsize=8.5, fontweight=("bold" if is_p5 else "normal"),
        color=("#1E8449" if is_p5 else "#2C3E50"),
    )

# 2. Plot Single-Stage Baselines
for sid, d in single_stage.items():
    is_ss_ft = sid == "SS-FT"
    ax2.scatter(
        d["latency"], d["f1"],
        color=("#E74C3C" if is_ss_ft else "#E67E22"),
        marker=("*" if is_ss_ft else "D"),
        s=(450 if is_ss_ft else 140),
        zorder=(7 if is_ss_ft else 5),
        edgecolors="black" if is_ss_ft else "white",
        linewidths=1.2,
    )
    
    if is_ss_ft:
        label_text = f"★ {sid} (Global Optimum: {d['f1']:.4f}, {d['latency']}s)"
        ax2.annotate(
            label_text,
            xy=(d["latency"], d["f1"]),
            xytext=(d["latency"] - 0.4, d["f1"] + 0.025),
            fontsize=9, fontweight="bold",
            color="#C0392B",
        )
    else:
        label_text = f"{sid} ({d['f1']:.4f})"
        ax2.annotate(
            label_text,
            xy=(d["latency"], d["f1"]),
            xytext=(d["latency"] - 1.2, d["f1"] - 0.025),
            fontsize=8.5, fontweight="bold",
            color="#B9770E",
        )

# Visual highlight Pareto Frontier line: SS-FT (1.91s) -> P5 (2.46s)
ax2.plot([1.91, 2.46], [0.9737, 0.9737], color="#E74C3C", linestyle=":", linewidth=2.0, alpha=0.8, zorder=3)

# Latency Tiers Background Shading
ax2.axvspan(0.0, 3.5, alpha=0.08, color="green", label="Tier 3: Co-residency (<3.5s)")
ax2.axvspan(3.5, 6.0, alpha=0.08, color="orange", label="Tier 2: Context Switch (3.5–6s)")
ax2.axvspan(6.0, 17.0, alpha=0.08, color="red", label="Tier 1: Full VRAM Reload (>6s)")

# Legend
legend_handles = [
    mpatches.Patch(color=v["color"], label=v["label"])
    for v in cat_styles.values()
]
legend_handles.append(mpatches.Patch(color="#E74C3C", label="★ SS-FT — Global Pareto Optimum"))
ax2.legend(handles=legend_handles, fontsize=8.5, loc="lower right", framealpha=0.92, edgecolor="#CCCCCC")

# Axes & Titles
ax2.set_xlabel("Total Inference Latency per Document (seconds)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Overall Extraction F1-Score", fontsize=11, fontweight="bold")
ax2.set_title("Pareto Frontier: Extraction Accuracy vs. End-to-End Latency\n"
              "(Nine Two-Stage Pipelines & Single-Stage Baselines on RTX 4070 Ti 12GB)",
              fontsize=11.5, fontweight="bold", pad=12)
ax2.set_xlim(0.5, 16.5)
ax2.set_ylim(0.60, 1.03)
ax2.grid(True, linestyle="--", alpha=0.35, color="#888888")
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig2.savefig("Paper Acaitech/figure2_pareto.png", dpi=300, bbox_inches="tight")
print("[OK] Berhasil generate: Paper Acaitech/figure2_pareto.png")
plt.close(fig2)


# ─── FIGURE 3: Ablation Delta Grouped Bar Chart ───────────────────────────────

fig3, ax3 = plt.subplots(figsize=(9, 6))

x = np.arange(len(llm_labels))
bar_w = 0.32
offset = bar_w / 2

def bar_colors(vals):
    return ["#27AE60" if v > 0 else "#E74C3C" for v in vals]

bars_total = ax3.bar(x - offset, total_delta, bar_w,
                     color=bar_colors(total_delta),
                     label="total_price Δ",
                     edgecolor="white", linewidth=0.8, zorder=3)
bars_items = ax3.bar(x + offset, items_delta, bar_w,
                     color=bar_colors(items_delta),
                     label="menu_items_count Δ",
                     edgecolor="white", linewidth=0.8, zorder=3,
                     hatch="///", alpha=0.9)

# Baseline Line
ax3.axhline(0, color="#2C3E50", linewidth=1.3, zorder=4)

# Add Data Labels
for bar in bars_total:
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    dy = 0.5 if h >= 0 else -0.8
    ax3.text(bar.get_x() + bar.get_width() / 2, h + dy,
             f"{h:+.2f}", ha="center", va=va, fontsize=9, fontweight="bold",
             color="#145A32" if h >= 0 else "#7B1A1A")

for bar in bars_items:
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    dy = 0.5 if h >= 0 else -0.8
    ax3.text(bar.get_x() + bar.get_width() / 2, h + dy,
             f"{h:+.2f}", ha="center", va=va, fontsize=9, fontweight="bold",
             color="#145A32" if h >= 0 else "#7B1A1A")

# Legend
legend_handles3 = [
    mpatches.Patch(color="#27AE60", label="Positive Δ (FT > Base)"),
    mpatches.Patch(color="#E74C3C", label="Negative Δ (FT < Base)"),
    mpatches.Patch(facecolor="#7F8C8D", hatch="///", edgecolor="white", label="menu_items_count field"),
    mpatches.Patch(facecolor="#7F8C8D", edgecolor="white", label="total_price field"),
]
ax3.legend(handles=legend_handles3, fontsize=8.5, loc="lower right", framealpha=0.92, edgecolor="#CCCCCC")

# Axes & Titles
ax3.set_xticks(x)
ax3.set_xticklabels(llm_labels, fontsize=11, fontweight="bold")
ax3.set_ylabel("F1 Delta (percentage points, FT − Base)", fontsize=11, fontweight="bold")
ax3.set_title("Effect of CORD-v2 Fine-Tuning on Extraction Accuracy by Field\n"
              "(Fine-Tuned vs. Identical Untuned Base, Δ = FT − Base across Stage 2 LLMs)",
              fontsize=11.5, fontweight="bold", pad=12)
ax3.grid(True, axis="y", linestyle="--", alpha=0.35, color="#888888", zorder=0)
ax3.spines[["top", "right"]].set_visible(False)

y_min = min(items_delta) - 5
ax3.set_ylim(y_min, max(total_delta) + 4)

plt.tight_layout()
fig3.savefig("Paper Acaitech/figure3_ablation_delta.png", dpi=300, bbox_inches="tight")
print("[OK] Berhasil generate: Paper Acaitech/figure3_ablation_delta.png")
plt.close(fig3)
