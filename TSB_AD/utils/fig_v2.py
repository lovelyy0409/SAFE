# -*- coding: utf-8 -*-

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .basic_metrics import basic_metricor


METRIC_KEYS = (
    "AUC-ROC",
    "AUC-PR",
    "VUS-ROC",
    "VUS-PR",
    "Standard-F1",
    "R-based-F1",
)


def _as_1d(values, length=None):
    values = np.asarray(values, dtype=float).reshape(-1)
    if length is None or len(values) == length:
        return values
    if len(values) == 0:
        return np.zeros(length, dtype=float)
    if len(values) > length:
        return values[:length]
    return np.concatenate([values, np.full(length - len(values), values[-1])])


def _safe_name(text):
    return str(text).replace(" ", "_").replace(os.sep, "_")


def _metric_text(metrics_dict):
    if not metrics_dict:
        return ""
    parts = []
    for key in METRIC_KEYS:
        if key in metrics_dict:
            name = "BestF1" if key == "Standard-F1" else key
            parts.append(f"{name}={metrics_dict[key]:.3f}")
    return "  ".join(parts)


def _add_anomaly(ax, ranges, y, color_fill, color_line, max_length):
    for start, end in ranges:
        if start >= max_length:
            continue
        end = min(end, max_length - 1)
        ax.axvspan(start, end, color=color_fill, alpha=0.22, lw=0, zorder=0)
        if start == end:
            ax.scatter(start, y[start], color=color_line, s=18, zorder=3)
        else:
            ax.plot(
                np.arange(start, end + 1),
                y[start:end + 1],
                color=color_line,
                linewidth=1.8,
                zorder=2,
            )


def _beautify(ax, plot_range):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.set_xlim(plot_range)


def _maybe_threshold(ax, score, show_threshold, color):
    if not show_threshold:
        return
    threshold = float(np.mean(score) + 0.55 * np.std(score))
    ax.axhline(
        threshold,
        color=color,
        linestyle="--",
        linewidth=1.2,
        label=f"Threshold={threshold:.3f}",
    )
    ax.legend(frameon=False, loc="upper right")


def plot_detection_score_v2(
    data,
    label,
    score,
    slidingWindow,
    fileName,
    modelName,
    save_dir,
    plotRange=None,
    metrics_dict=None,
    show_threshold=False,
    channel=0,
):
    os.makedirs(save_dir, exist_ok=True)

    data = np.asarray(data, dtype=float)
    label = np.asarray(label).astype(int).reshape(-1)
    max_length = min(len(label), len(data), len(score))
    score = _as_1d(score, max_length)
    label = label[:max_length]
    x = np.arange(max_length)
    y = data[:max_length, channel] if data.ndim > 1 else data[:max_length]

    if plotRange is None:
        plotRange = [0, max_length]

    grader = basic_metricor()
    range_anomaly = grader.range_convers_new(label)

    colors = {
        "series": "#1F1F1F",
        "score": "#1F77B4",
        "threshold": "#D62728",
        "anomaly_fill": "#E8E8E8",
        "score_anomaly_fill": "#F4A6A6",
        "anomaly_line": "#D62728",
    }

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "figure.dpi": 200,
    })

    fig = plt.figure(figsize=(12, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 1)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)

    ax1.plot(x, y, color=colors["series"], linewidth=1.4, zorder=1)
    _add_anomaly(ax1, range_anomaly, y, colors["anomaly_fill"], colors["anomaly_line"], max_length)
    ax1.set_title("Raw Time Series")
    ax1.set_ylabel("Value")
    ax1.tick_params(labelbottom=False)
    _beautify(ax1, plotRange)

    for start, end in range_anomaly:
        if start < max_length:
            #ax2.axvspan(start, min(end, max_length - 1), color=colors["score_anomaly_fill"], alpha=0.22, lw=0, zorder=0)
            pass
    ax2.plot(x, score, color=colors["score"])
    _maybe_threshold(ax2, score, show_threshold, colors["threshold"])
    ax2.set_title("Anomaly Score")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, (float(np.mean(score) + 3.0 * np.std(score))) * 1.6)
    _beautify(ax2, plotRange)

    #fig.suptitle(f"{fileName} | {modelName} | Window={slidingWindow}", y=1.02, fontsize=14, fontweight="bold")
    text = _metric_text(metrics_dict)
    if text:
        fig.text(0.5, -0.01, text, ha="center", va="top", fontsize=10, color="#444444")

    save_path = os.path.join(save_dir, f"{_safe_name(fileName)}_{_safe_name(modelName)}_detection.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path


def plot_low_high_score_v2(
    data,
    label,
    score,
    low_score,
    high_score,
    slidingWindow,
    fileName,
    modelName,
    save_dir,
    plotRange=None,
    metrics_dict=None,
    show_threshold=False,
    show_metrics=False,
    channel=0,
):
    os.makedirs(save_dir, exist_ok=True)

    data = np.asarray(data, dtype=float)
    label = np.asarray(label).astype(int).reshape(-1)
    max_length = min(len(label), len(data), len(low_score), len(high_score))
    low_score = _as_1d(low_score, max_length)
    high_score = _as_1d(high_score, max_length)
    score = _as_1d(score, max_length)
    label = label[:max_length]
    x = np.arange(max_length)
    y = data[:max_length, channel] if data.ndim > 1 else data[:max_length]

    if plotRange is None:
        plotRange = [0, max_length]

    threshold = float(np.mean(score) + 3.0 * np.std(score))


    grader = basic_metricor()
    range_anomaly = grader.range_convers_new(label)

    colors = {
        "series": "#1F1F1F",
        "low": "#9467BD",
        "high": "#17BECF",
        "threshold": "#D62728",
        "anomaly_fill": "#E8E8E8",
        "score_anomaly_fill": "#F4A6A6",
        "anomaly_line": "#D62728",
    }

    fig = plt.figure(figsize=(12, 8.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 1)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)

    ax1.plot(x, y, color=colors["series"], linewidth=1.4, zorder=1)
    _add_anomaly(ax1, range_anomaly, y, colors["anomaly_fill"], colors["anomaly_line"], max_length)
    ax1.set_title("Raw Time Series")
    ax1.set_ylabel("Value")
    ax1.tick_params(labelbottom=False)
    _beautify(ax1, plotRange)

    for ax in (ax2, ax3):
        for start, end in range_anomaly:
            if start < max_length:
                #ax.axvspan(start, min(end, max_length - 1), color=colors["score_anomaly_fill"], alpha=0.22, lw=0, zorder=0)
                pass

    ax2.plot(x, low_score, color=colors["low"])
    _maybe_threshold(ax2, low_score, show_threshold, colors["threshold"])
    ax2.set_title("Spectral Anchor Reconstruction Score")
    ax2.set_ylabel("Anomaly Score")
    ax2.tick_params(labelbottom=False)
    ax2.set_ylim(0, threshold * 1.6)
    _beautify(ax2, plotRange)

    ax3.plot(x, high_score, color=colors["high"])
    _maybe_threshold(ax3, high_score, show_threshold, colors["threshold"])
    ax3.set_title("Flow Generation Anomaly Score")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Anomaly Score")
    ax3.set_ylim(0, threshold * 1.6)
    _beautify(ax3, plotRange)

    #fig.suptitle(f"{fileName} | {modelName} | Low/High Scores | Window={slidingWindow}", y=1.02, fontsize=14, fontweight="bold")
    text = _metric_text(metrics_dict) if show_metrics else ""
    if text:
        fig.text(0.5, -0.01, text, ha="center", va="top", fontsize=10, color="#444444")

    save_path = os.path.join(save_dir, f"{_safe_name(fileName)}_{_safe_name(modelName)}_low_high.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path
