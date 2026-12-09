# -*- coding: utf-8 -*-
"""
Plug-and-play anomaly detection visualization utilities.

Typical usage after an existing detector has produced `output`:

    from TSB_AD.evaluation.detection_case_plot import plot_detection_case

    fig_path = plot_detection_case(
        data=data,
        label=label,
        score=output,
        save_dir="benchmark_exp/eval/visualizations",
        file_name=args.filename,
        model_name=args.AD_Name,
        slidingWindow=slidingWindow,
    )
"""

import os
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import get_metrics


DEFAULT_METRIC_KEYS = ("AUC-ROC", "AUC-PR", "VUS-ROC", "VUS-PR", "Standard-F1")


def _safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def _align_to_length(values, length):
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) == length:
        return values
    if len(values) > length:
        return values[:length]
    if len(values) == 0:
        return np.zeros(length, dtype=float)
    return np.concatenate([values, np.full(length - len(values), values[-1], dtype=float)])


def _normalize_1d(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    v_min = np.nanmin(values)
    v_max = np.nanmax(values)
    if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max - v_min < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - v_min) / (v_max - v_min)


def _anomaly_spans(label):
    label = np.asarray(label).astype(int)
    spans = []
    start = None
    for i, value in enumerate(label):
        if value == 1 and start is None:
            start = i
        elif value == 0 and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(label) - 1))
    return spans


def make_threshold(score, method="mean_std", std_coef=3.0, quantile=0.99):
    """
    Build a point-wise threshold from anomaly/reconstruction score.

    method:
        - "mean_std": mean(score) + std_coef * std(score)
        - "quantile": quantile(score, quantile)
    """
    score = np.asarray(score, dtype=float).reshape(-1)
    if method == "mean_std":
        return float(np.mean(score) + std_coef * np.std(score))
    if method == "quantile":
        return float(np.quantile(score, quantile))
    raise ValueError("method must be 'mean_std' or 'quantile'")


def get_point_cases(label, pred):
    """
    Return boolean masks for TP, FP, TN, FN.
    """
    label = np.asarray(label).astype(bool)
    pred = np.asarray(pred).astype(bool)
    return {
        "TP": pred & label,
        "FP": pred & ~label,
        "TN": ~pred & ~label,
        "FN": ~pred & label,
    }


def plot_detection_case(
    data,
    label,
    score,
    save_dir,
    file_name="case",
    model_name="Detector",
    slidingWindow=100,
    pred=None,
    threshold=None,
    threshold_method="mean_std",
    threshold_std=3.0,
    threshold_quantile=0.99,
    metrics=None,
    save_score_csv=False,
    figsize=(16, 10),
    dpi=180,
):
    """
    Plot a three-panel anomaly detection case from already-computed detector output.

    Args:
        data: Original multivariate time series, shape [T, C] or [T].
        label: Ground-truth labels, shape [T].
        score: Detector anomaly/reconstruction score, shape [T] or shorter window score.
        save_dir: Output folder.
        file_name: Used in plot title and output file name.
        model_name: Used in plot title and output file name.
        slidingWindow: Window size for VUS metrics.
        pred: Optional binary prediction. If None, score > threshold is used.
        threshold: Optional threshold. If None, built by threshold_method.
        threshold_method: "mean_std" or "quantile".
        threshold_std: std multiplier for "mean_std".
        threshold_quantile: quantile value for "quantile".
        metrics: Optional metrics dict. If None, get_metrics(score, label, pred=pred) is called.
        save_score_csv: Whether to also save per-time score/pred/case CSV.

    Returns:
        The saved figure path.
    """
    os.makedirs(save_dir, exist_ok=True)

    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        series = data
    else:
        series = np.mean(data, axis=1)

    label = np.asarray(label).astype(int).reshape(-1)
    score = _align_to_length(score, len(label))
    series_norm = _normalize_1d(_align_to_length(series, len(label)))

    if threshold is None:
        threshold = make_threshold(
            score,
            method=threshold_method,
            std_coef=threshold_std,
            quantile=threshold_quantile,
        )
    if pred is None:
        pred = score > threshold
    else:
        pred = np.asarray(pred).astype(bool).reshape(-1)
        if len(pred) != len(label):
            pred = _align_to_length(pred.astype(float), len(label)).astype(bool)

    if metrics is None:
        metrics = get_metrics(score, label, slidingWindow=slidingWindow, pred=pred)

    cases = get_point_cases(label, pred)
    x = np.arange(len(label))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.0, 1.2]},
    )
    fig.suptitle(f"{model_name} on {file_name}", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(x, series_norm, color="#1f4e79", linewidth=1.0, label="Channel-mean normalized series")
    for start, end in _anomaly_spans(label):
        ax.axvspan(start, end, color="#d62728", alpha=0.22)
    ax.set_title("Original series: channel mean + global normalization, red spans are ground-truth anomalies")
    ax.set_ylabel("Norm value")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(x, score, color="#2a9d8f", linewidth=1.0, label="Anomaly/reconstruction score")
    ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.2, label=f"Threshold = {threshold:.6g}")
    ax.set_title("Detector score and threshold")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(x, series_norm, color="#b8b8b8", linewidth=0.8, label="Channel-mean normalized series")
    ax.scatter(x[cases["TN"]], series_norm[cases["TN"]], s=8, color="#c9c9c9", alpha=0.45, label="TN")
    ax.scatter(x[cases["TP"]], series_norm[cases["TP"]], s=18, color="#d62728", alpha=0.9, label="TP")
    ax.scatter(x[cases["FP"]], series_norm[cases["FP"]], s=18, color="#f4a261", alpha=0.9, label="FP")
    ax.scatter(x[cases["FN"]], series_norm[cases["FN"]], s=22, color="#1d4ed8", marker="x", alpha=0.95, label="FN")
    ax.set_title("Point-wise prediction cases on normalized original series")
    ax.set_ylabel("Norm value")
    ax.set_xlabel("Time index")
    ax.legend(loc="upper right", ncol=4)
    ax.grid(alpha=0.25)

    metric_text = " | ".join(
        f"{key if key != 'Standard-F1' else 'stdF1'}={metrics.get(key, np.nan):.4f}"
        for key in DEFAULT_METRIC_KEYS
    )
    fig.text(0.5, 0.018, metric_text, ha="center", fontsize=12)
    fig.tight_layout(rect=[0, 0.045, 1, 0.96])

    stem = os.path.splitext(os.path.basename(str(file_name)))[0]
    fig_path = os.path.join(save_dir, f"{_safe_name(model_name)}__{_safe_name(stem)}.png")
    fig.savefig(fig_path, dpi=dpi)
    plt.close(fig)

    if save_score_csv:
        case_name = np.full(len(label), "TN", dtype=object)
        case_name[cases["TP"]] = "TP"
        case_name[cases["FP"]] = "FP"
        case_name[cases["FN"]] = "FN"
        score_csv = os.path.join(save_dir, f"{_safe_name(model_name)}__{_safe_name(stem)}_scores.csv")
        pd.DataFrame(
            {
                "time": x,
                "series_norm": series_norm,
                "score": score,
                "threshold": threshold,
                "label": label,
                "pred": pred.astype(int),
                "case": case_name,
            }
        ).to_csv(score_csv, index=False)

    return fig_path


def plot_residual_flow_case(
    residual,
    modeled_residual,
    label,
    residual_score,
    save_dir,
    file_name="residual_case",
    model_name="Residual_FMTS",
    slidingWindow=100,
    pred=None,
    threshold=None,
    threshold_method="mean_std",
    threshold_std=3.0,
    threshold_quantile=0.99,
    metrics=None,
    figsize=(16, 7),
    dpi=180,
):
    """
    Plot residual sequence, flow-modeled residual sequence, and residual anomaly score.

    This is plug-and-play: pass already-computed residual, modeled_residual, label,
    and residual_score. It does not train or run any detector.
    """
    os.makedirs(save_dir, exist_ok=True)

    label = np.asarray(label).astype(int).reshape(-1)
    residual = np.asarray(residual, dtype=float)
    modeled_residual = np.asarray(modeled_residual, dtype=float)
    residual_score = _align_to_length(residual_score, len(label))

    if residual.ndim == 1:
        residual_series = residual
    else:
        residual_series = np.mean(residual, axis=1)
    if modeled_residual.ndim == 1:
        modeled_series = modeled_residual
    else:
        modeled_series = np.mean(modeled_residual, axis=1)

    residual_series = _normalize_1d(_align_to_length(residual_series, len(label)))
    modeled_series = _normalize_1d(_align_to_length(modeled_series, len(label)))

    if threshold is None:
        threshold = make_threshold(
            residual_score,
            method=threshold_method,
            std_coef=threshold_std,
            quantile=threshold_quantile,
        )
    if pred is None:
        pred = residual_score > threshold
    else:
        pred = np.asarray(pred).astype(bool).reshape(-1)
        if len(pred) != len(label):
            pred = _align_to_length(pred.astype(float), len(label)).astype(bool)

    if metrics is None:
        metrics = get_metrics(residual_score, label, slidingWindow=slidingWindow, pred=pred)

    x = np.arange(len(label))
    fig, axes = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
    )
    fig.suptitle(f"{model_name} residual modeling on {file_name}", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(x, residual_series, color="#1f4e79", linewidth=1.0, label="Residual: mean over channels + normalization")
    ax.plot(x, modeled_series, color="#e76f51", linewidth=1.0, alpha=0.9, label="Flow-modeled residual: mean over channels + normalization")
    for start, end in _anomaly_spans(label):
        ax.axvspan(start, end, color="#d62728", alpha=0.18)
    ax.set_title("Residual term and flow-modeled residual term, red spans are ground-truth anomalies")
    ax.set_ylabel("Norm value")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(x, residual_score, color="#2a9d8f", linewidth=1.0, label="Residual anomaly score")
    ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.2, label=f"Threshold = {threshold:.6g}")
    ax.set_title("Residual anomaly score and threshold")
    ax.set_ylabel("Score")
    ax.set_xlabel("Time index")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)

    metric_text = " | ".join(
        f"{key if key != 'Standard-F1' else 'stdF1'}={metrics.get(key, np.nan):.4f}"
        for key in DEFAULT_METRIC_KEYS
    )
    fig.text(0.5, 0.018, metric_text, ha="center", fontsize=12)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])

    stem = os.path.splitext(os.path.basename(str(file_name)))[0]
    fig_path = os.path.join(save_dir, f"{_safe_name(model_name)}__residual_flow__{_safe_name(stem)}.png")
    fig.savefig(fig_path, dpi=dpi)
    plt.close(fig)
    return fig_path
