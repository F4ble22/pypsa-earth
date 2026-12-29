#!/usr/bin/env python3
# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""
Analysiert Strompreise (Grenzkosten) aus gelösten PyPSA-Earth Netzwerken.

Extrahiert:
- Stündliche Strompreise (marginal prices) für DE-Busse
- Negative Mittagspreise (11-15 Uhr): Häufigkeit, Dauer, minimale Preise
- Abendliche Preisspitzen (~19 Uhr): Häufigkeit, Höhe
- Allgemeine Preisstatistiken (Mittel, P95, P99, Volatilität)

Vergleich über Szenarien (AC-Durchdringung x Jahr).
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import pypsa
from ac_utils import local_hours


def extract_de_prices(network_path: str) -> pd.DataFrame:
    """
    Lädt ein gelöstes PyPSA-Netzwerk und extrahiert stündliche Strompreise.

    Preise = marginale Kosten der Busse (network.buses_t.marginal_price).
    Für DE werden alle Busse mit country='DE' gemittelt (load-weighted).
    """
    n = pypsa.Network(network_path)

    if hasattr(n, "buses_t") and hasattr(n.buses_t, "marginal_price"):
        mp = n.buses_t.marginal_price
    else:
        # Fallback:dispatch dual prices
        mp = n.buses_t.marginal_price if hasattr(n.buses_t, "marginal_price") else None

    if mp is None or mp.empty:
        raise ValueError(f"Keine marginal_price in {network_path} gefunden")

    # DE-Busse filtern
    de_buses = (
        n.buses[n.buses.country == "DE"].index
        if "country" in n.buses.columns
        else n.buses.index
    )
    de_cols = [c for c in mp.columns if c in de_buses]

    if not de_cols:
        de_cols = list(mp.columns)

    # Load-weighted average price for DE
    loads = n.loads[n.loads.bus.isin(de_cols)] if "bus" in n.loads.columns else None
    if (
        loads is not None
        and not loads.empty
        and hasattr(n, "loads_t")
        and hasattr(n.loads_t, "p_set")
    ):
        p_set = n.loads_t.p_set
        de_load_cols = [c for c in p_set.columns if c in de_cols]
        if de_load_cols:
            weights = p_set[de_load_cols].sum()
            weights = weights / weights.sum()
            de_price = (mp[de_cols] * weights).sum(axis=1)
        else:
            de_price = mp[de_cols].mean(axis=1)
    else:
        de_price = mp[de_cols].mean(axis=1)

    df = pd.DataFrame({"price_eur_mwh": de_price})
    df.index = pd.to_datetime(df.index)
    return df


def compute_price_metrics(
    price_df: pd.DataFrame, timezone: str = "Europe/Berlin"
) -> dict:
    """Berechnet Kennzahlen für Strompreise."""
    p = price_df["price_eur_mwh"]
    hours = local_hours(price_df.index, timezone)

    # Negative Mittagspreise (11-15 Uhr)
    midday = p[(hours >= 11) & (hours <= 15)]
    neg_midday = midday[midday < 0]

    # Abendliche Peaks (17-21 Uhr, Fokus 19h)
    evening = p[(hours >= 17) & (hours <= 21)]
    peak_19h = p[hours == 19]

    return {
        "timezone": timezone,
        "mean_price": p.mean(),
        "median_price": p.median(),
        "p95_price": p.quantile(0.95),
        "p99_price": p.quantile(0.99),
        "min_price": p.min(),
        "max_price": p.max(),
        "std_price": p.std(),
        "neg_price_hours_total": int((p < 0).sum()),
        "neg_price_hours_pct": float((p < 0).mean() * 100),
        "neg_midday_hours": int((midday < 0).sum()),
        "neg_midday_pct": float((midday < 0).mean() * 100) if len(midday) > 0 else 0,
        "min_midday_price": float(midday.min()) if len(midday) > 0 else np.nan,
        "evening_peak_mean": float(evening.mean()) if len(evening) > 0 else np.nan,
        "evening_peak_max": float(evening.max()) if len(evening) > 0 else np.nan,
        "peak_19h_mean": float(peak_19h.mean()) if len(peak_19h) > 0 else np.nan,
        "peak_19h_max": float(peak_19h.max()) if len(peak_19h) > 0 else np.nan,
        "hours_above_100": int((p > 100).sum()),
        "hours_above_200": int((p > 200).sum()),
    }


def analyze_scenario(
    network_path: str, label: str, timezone: str = "Europe/Berlin"
) -> dict:
    """Analysiert ein einzelnes Szenario."""
    price_df = extract_de_prices(network_path)
    metrics = compute_price_metrics(price_df, timezone)
    metrics["scenario"] = label
    metrics["network"] = os.path.basename(network_path)
    return metrics, price_df


def compare_scenarios(
    network_paths: dict, timezone: str = "Europe/Berlin"
) -> pd.DataFrame:
    """
    Vergleicht mehrere Szenarien.

    Parameters
    ----------
    network_paths : dict
        {label: path_to_network.nc}
    """
    all_metrics = []
    all_prices = {}

    for label, path in network_paths.items():
        metrics, price_df = analyze_scenario(path, label, timezone)
        all_metrics.append(metrics)
        all_prices[label] = price_df

    metrics_df = pd.DataFrame(all_metrics).set_index("scenario")
    return metrics_df, all_prices


def main():
    parser = argparse.ArgumentParser(
        description="Strompreisanalyse für PyPSA-Earth Szenarien"
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        required=True,
        help="Pfade zu gelösten Netzwerken (.nc) mit Label: label=path",
    )
    parser.add_argument(
        "--output-dir", default="results/analysis", help="Ausgabeverzeichnis"
    )
    parser.add_argument("--plot", action="store_true", help="Plots erstellen")
    parser.add_argument("--timezone", default="Europe/Berlin")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    network_paths = {}
    for item in args.networks:
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            label = os.path.basename(item).replace(".nc", "")
            path = item
        network_paths[label] = path

    metrics_df, all_prices = compare_scenarios(network_paths, args.timezone)
    metrics_df.to_csv(os.path.join(args.output_dir, "price_metrics_comparison.csv"))
    print("\n=== Strompreis-Kennzahlen Szenarienvergleich ===")
    print(metrics_df.round(2).to_string())

    # Stündliche Preise speichern
    for label, df in all_prices.items():
        df.to_csv(os.path.join(args.output_dir, f"hourly_prices_{label}.csv"))

    # Durchschnittlicher Tagesgang
    hourly_avg = pd.DataFrame(
        {
            label: df.groupby(local_hours(df.index, args.timezone))[
                "price_eur_mwh"
            ].mean()
            for label, df in all_prices.items()
        }
    )
    hourly_avg.to_csv(os.path.join(args.output_dir, "daily_profile_comparison.csv"))

    if args.plot:
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

            # Tagesgang
            ax = axes[0]
            hourly_avg.plot(ax=ax)
            ax.set_ylabel("Strompreis (EUR/MWh)")
            ax.set_xlabel("Stunde des Tages")
            ax.set_title("Durchschnittlicher Strompreis-Tagesgang nach Szenario (DE)")
            ax.axhline(y=0, color="grey", linestyle="--", alpha=0.5)
            ax.legend(title="Szenario")

            # Preisdauerlinie
            ax = axes[1]
            for label, df in all_prices.items():
                sorted_prices = df["price_eur_mwh"].sort_values(ascending=False).values
                ax.plot(range(len(sorted_prices)), sorted_prices, label=label)
            ax.set_ylabel("Strompreis (EUR/MWh)")
            ax.set_xlabel("Stunden (sortiert)")
            ax.set_title("Preisdauerlinie nach Szenario (DE)")
            ax.axhline(y=0, color="grey", linestyle="--", alpha=0.5)
            ax.legend(title="Szenario")

            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, "price_comparison.png"), dpi=150)
            print(f"\nPlot gespeichert: {args.output_dir}/price_comparison.png")
        except ImportError:
            print("matplotlib nicht verfügbar, keine Plots erstellt")


if __name__ == "__main__":
    main()
