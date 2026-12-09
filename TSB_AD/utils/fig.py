from .basic_metrics import basic_metricor
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.patches import Patch


def plotFig(
    data,
    label,
    score,
    slidingWindow,
    fileName,
    modelName,
    threshold=None,
    plotRange=None,
    metrics_dict=None,
    low_score=None,
    high_score=None,
):

    grader = basic_metricor()

    if threshold is None:
            threshold = np.mean(score) + 3 * np.std(score)
    preds = score > threshold

    range_anomaly = grader.range_convers_new(label)

    extra_scores = []
    if low_score is not None:
        low_score = np.asarray(low_score)
        print(len(low_score))
        extra_scores.append(("Low Score", low_score, "#9467BD", "Low"))
    if high_score is not None:
        high_score = np.asarray(high_score)
        extra_scores.append(("High Score", high_score, "#17BECF", "High"))

    max_length = min(len(score), len(label), len(data), *[len(s[1]) for s in extra_scores])
    if plotRange is None:
        plotRange = [0, max_length]

    variable = 0
    x = np.arange(max_length)
    y = data[:max_length, variable] if data.ndim > 1 else data[:max_length]
    score_plot = score[:max_length]
    label_plot = label[:max_length]
    preds_plot = preds[:max_length]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "figure.dpi": 200
    })

    colors = {
        "series":        "#1F1F1F",  # 近黑，原始时序（最稳重）
        "score":         "#1F77B4",  # Tableau 蓝，异常分数（经典学术色）
        "threshold":     "#D62728",  # Tableau 红，阈值虚线
        "anomaly_fill":  "#E8E8E8",  # 中性浅灰，异常区域底色
        "anomaly_line":  "#D62728",  # Tableau 红，真实异常段
        "tn":            "#BDC3C7",  # 浅灰
        "fn":            "#FF7F0E",  # Tableau 橙，漏报
        "fp":            "#2CA02C",  # Tableau 绿，误报
        "tp":            "#D62728",  # Tableau 红，命中
    }

    n_rows = 3 + len(extra_scores)
    fig_height = 8.6 + 1.6 * len(extra_scores)
    fig = plt.figure(figsize=(12, fig_height), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 1)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    extra_axes = [fig.add_subplot(gs[i, 0], sharex=ax1) for i in range(2, 2 + len(extra_scores))]
    ax3 = fig.add_subplot(gs[n_rows - 1, 0], sharex=ax1)

    def beautify(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
        ax.set_xlim(plotRange)

    def add_anomaly_spans(ax, alpha=0.15):
        for r in range_anomaly:
            st, ed = r[0], r[1]
            if st >= max_length:
                continue
            ed = min(ed, max_length - 1)
            ax.axvspan(st, ed, color=colors["anomaly_fill"], alpha=alpha, lw=0, zorder=0)

    # subplot 1
    ax1.plot(x, y, color=colors["series"], linewidth=1.4, zorder=1)
  
    for r in range_anomaly:
        st, ed = r[0], r[1]
        if st >= max_length:
            continue
        ed = min(ed, max_length - 1)
        ax1.axvspan(st, ed, color=colors["anomaly_fill"], alpha=0.22, lw=0, zorder=0)
        if st == ed:
            ax1.scatter(st, y[st], color=colors["anomaly_line"], s=18, zorder=3)
        else:
            ax1.plot(np.arange(st, ed + 1), y[st:ed + 1],
                     color=colors["anomaly_line"], linewidth=1.8, zorder=2)
    ax1.set_title("Raw Time Series")
    ax1.set_ylabel("Value")
    ax1.tick_params(labelbottom=False)
    beautify(ax1)

    # subplot 2
    add_anomaly_spans(ax2, alpha=0.15)
    ax2.plot(x, score_plot, color=colors["score"])
    ax2.axhline(threshold, color=colors["threshold"], linestyle="--", linewidth=1.2, label="Threshold")
    ax2.set_title("Anomaly Score")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, threshold * 1.5)
    ax2.legend(frameon=False, loc="upper right")
    ax2.tick_params(labelbottom=False)
    beautify(ax2)

    # optional score components
    for ax_extra, (title, component_score, color, ylabel) in zip(extra_axes, extra_scores):
        add_anomaly_spans(ax_extra, alpha=0.12)
        ax_extra.plot(x, component_score[:max_length], color=color)
        ax_extra.set_title(title)
        ax_extra.set_ylabel(ylabel)
        ax_extra.tick_params(labelbottom=False)
        ax_extra.set_ylim(0, threshold * 1.5)
        beautify(ax_extra)

    # subplot 3: TN/FN/FP/TP
    add_anomaly_spans(ax3, alpha=0.10)
    ax3.plot(x, y, color="#B0B7C3", linewidth=1.0, alpha=0.75, zorder=1)

    index = label_plot + 2 * preds_plot
    color_map = {
        0: colors["tn"],  # TN
        1: colors["fn"],  # FN
        2: colors["fp"],  # FP
        3: colors["tp"]   # TP
    }
    colors_scatter = np.vectorize(color_map.get)(index)
    ax3.scatter(x, y, c=colors_scatter, s=14, marker='o', zorder=2)

    handles = [
        Patch(color=colors["tn"], label="TN"),
        Patch(color=colors["fn"], label="FN"),
        Patch(color=colors["fp"], label="FP"),
        Patch(color=colors["tp"], label="TP"),
    ]
    ax3.legend(handles=handles, frameon=False, loc="upper right")
    ax3.set_title("Point-wise Detection Results")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Value")
    beautify(ax3)

    fig.suptitle(f"{fileName} | {modelName} | Window={slidingWindow}", y=1.02, fontsize=14, fontweight="bold")
    if metrics_dict is not None:
        metric_text = (
            f"AUC-ROC={metrics_dict['AUC-ROC']:.3f}  "
            f"AUC-PR={metrics_dict['AUC-PR']:.3f}  "
            f"VUS-ROC={metrics_dict['VUS-ROC']:.3f}  "
            f"VUS-PR={metrics_dict['VUS-PR']:.3f}  "
            f"BestF1={metrics_dict['Standard-F1']:.3f}  "
            f"RangeF1={metrics_dict['R-based-F1']:.3f}"
        )
    else:
        metric_text = ""
    fig.text(0.5, -0.01, metric_text, ha="center", va="top", fontsize=10, color="#444444")

    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)
    safe_file_name = f"{fileName}_{modelName}.png".replace(" ", "_")
    save_path = os.path.join(save_dir, safe_file_name)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Success: Figure saved to {save_path}")
    plt.close(fig)


def printResult(data, label, score, slidingWindow, fileName, modelName):
    grader = basic_metricor()
    R_AUC = grader.RangeAUC(labels=label, score=score, window=slidingWindow, plot_ROC=False)
    L = grader.metric_new(label, score, plot_ROC=False)
    L.append(R_AUC)
    return L
