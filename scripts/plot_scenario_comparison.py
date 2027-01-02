#!/usr/bin/env python3
# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""
Erstellt Vergleichsplots für AC-Szenarien (Seminararbeit).

Plots:
1. Strompreis-Tagesgang je Szenario (DE)
2. Preisdauerlinien je Szenario
3. Negative Mittagspreise vs. Abendpeaks (Scatter/Bar)
4. Kennzahlen-Vergleich (Barplot: mean, p95, negative hours %)
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)

SCENARIO_COLORS = {
    "base": "#2196F3",
    "ac35": "#FF9800",
    "ac40": "#FFCA28",
    "ac45": "#FF7043",
    "ac50": "#F44336",
}


def load_analysis_results(analysis_dir: str):
    """Lädt die Analyseergebnisse aus dem analyse_electricity_prices.py Output."""
    metrics_path = os.path.join(analysis_dir, "price_metrics_comparison.csv")
    daily_path = os.path.join(analysis_dir, "daily_profile_comparison.csv")

    metrics = pd.read_csv(metrics_path, index_col=0)
    daily = pd.read_csv(daily_path, index_col=0)

    hourly = {}
    for f in os.listdir(analysis_dir):
        if f.startswith("hourly_prices_") and f.endswith(".csv"):
            label = f.replace("hourly_prices_", "").replace(".csv", "")
            hourly[label] = pd.read_csv(
                os.path.join(analysis_dir, f), index_col=0, parse_dates=True
            )

    return metrics, daily, hourly


def plot_daily_profile(daily: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    daily.plot(ax=ax, linewidth=2)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5, label="0 EUR/MWh")
    ax.axvspan(11, 15, alpha=0.1, color="blue", label="Mittag (11-15h)")
    ax.axvspan(17, 21, alpha=0.1, color="red", label="Abend (17-21h)")
    ax.set_xlabel("Stunde des Tages")
    ax.set_ylabel("Strompreis (EUR/MWh)")
    ax.set_title("Durchschnittlicher Strompreis-Tagesgang – DE (Szenarienvergleich)")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, "plot_daily_price_profile.png")
    plt.savefig(path)
    plt.close()
    return path


def plot_price_duration_curve(hourly: dict, output_dir: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, df in hourly.items():
        prices = df["price_eur_mwh"].dropna().sort_values(ascending=False).values
        ax.plot(
            np.arange(len(prices)) / len(prices) * 100, prices, label=label, linewidth=2
        )
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)
    ax.set_xlabel("Anteil der Stunden (%)")
    ax.set_ylabel("Strompreis (EUR/MWh)")
    ax.set_title("Preisdauerlinie – DE (Szenarienvergleich)")
    ax.legend(title="Szenario")
    plt.tight_layout()
    path = os.path.join(output_dir, "plot_price_duration_curve.png")
    plt.savefig(path)
    plt.close()
    return path


def plot_midday_vs_evening(metrics: pd.DataFrame, output_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(metrics))
    width = 0.35

    ax = axes[0]
    ax.bar(
        x,
        metrics["neg_midday_pct"],
        width,
        color="#2196F3",
        label="Negative Mittagspreise (%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.index, rotation=45, ha="right")
    ax.set_ylabel("% der Mittagsstunden mit negativem Preis")
    ax.set_title("Negative Mittagspreise (11-15h)")

    ax = axes[1]
    ax.bar(
        x - width / 2,
        metrics["peak_19h_mean"],
        width,
        color="#FF9800",
        label="Ø Preis 19h",
    )
    ax.bar(
        x + width / 2,
        metrics["peak_19h_max"],
        width,
        color="#F44336",
        label="Max Preis 19h",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.index, rotation=45, ha="right")
    ax.set_ylabel("Strompreis (EUR/MWh)")
    ax.set_title("Abendliche Preisspitze (19h)")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "plot_midday_vs_evening.png")
    plt.savefig(path)
    plt.close()
    return path


def plot_metrics_overview(metrics: pd.DataFrame, output_dir: str):
    cols = [
        "mean_price",
        "p95_price",
        "min_price",
        "neg_price_hours_pct",
        "hours_above_100",
    ]
    labels = [
        "Mittlerer Preis",
        "P95 Preis",
        "Min. Preis",
        "Neg. Preisstunden (%)",
        "Stunden >100 EUR",
    ]

    fig, axes = plt.subplots(1, len(cols), figsize=(16, 4))
    x = np.arange(len(metrics))
    for ax, col, lab in zip(axes, cols, labels):
        ax.bar(x, metrics[col], color="#4CAF50")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics.index, rotation=45, ha="right", fontsize=8)
        ax.set_title(lab, fontsize=9)
    plt.suptitle("Szenarienvergleich – Strompreis-Kennzahlen (DE)", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "plot_metrics_overview.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Szenarienvergleich-Plots für Seminararbeit"
    )
    parser.add_argument(
        "--analysis-dir", required=True, help="Verzeichnis mit Analyseergebnissen"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Ausgabeverzeichnis (default: analysis-dir/plots)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(args.analysis_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    metrics, daily, hourly = load_analysis_results(args.analysis_dir)

    paths = []
    paths.append(plot_daily_profile(daily, output_dir))
    if hourly:
        paths.append(plot_price_duration_curve(hourly, output_dir))
    paths.append(plot_midday_vs_evening(metrics, output_dir))
    paths.append(plot_metrics_overview(metrics, output_dir))

    print("Plots erstellt:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
