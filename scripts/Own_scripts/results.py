#!/usr/bin/env python3
# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Auswertung der AC-Szenarien für die Seminararbeit.

Standardmäßig wird das Netzwerk des Laufs ``de-cooling-ac35-6h`` analysiert.
Für den Vergleich der AC-Durchdringungen können mehrere Netze übergeben werden:

    python scripts/Own_scripts/results.py \
        --networks base=results/base/networks/base.nc \
        ac35=results/ac35/networks/ac35.nc \
        ac50=results/ac50/networks/ac50.nc

Die Preise werden für deutsche Busse lastgewichtet aggregiert. Alle Energie-
und Stundenangaben berücksichtigen ``snapshot_weightings``. Stundenbezogene
Auswertungen verwenden standardmäßig die Zeitzone ``Europe/Berlin``. Die
AC-Zusatzlast ist in den Bus-Lastprofilen enthalten und nicht als eigener
Load-Carrier separiert.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from ac_utils import local_hours

DEFAULT_NETWORK = ROOT / (
    "results/de-cooling-ac35-6h/networks/" "elec_s_20_ec_lcopt_Co2L-6h_2030.nc"
)
DEFAULT_OUTPUT_DIR = ROOT / "results/de-cooling-ac35-6h/analysis"


def parse_args():
    parser = argparse.ArgumentParser(
        description="AC-Projektauswertung: deutsche Strompreise, Lasten und Erzeugung."
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        default=None,
        metavar="LABEL=PFAD",
        help="Gelöste Netze; optional mit Label, z.B. base=results/base.nc.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Verzeichnis für CSV-Dateien und Plots.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Nur Tabellen exportieren, keine PNG-Plots erzeugen.",
    )
    parser.add_argument("--timezone", default="Europe/Berlin")
    return parser.parse_args()


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def parse_network(value):
    label, separator, path = value.partition("=")
    if not separator:
        path = label
        label = Path(path).stem
    if not label or not path:
        raise ValueError(f"Ungültige Netzwerkangabe: {value}")
    return label, project_path(path)


def safe_label(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)


def snapshot_hours(n):
    weights = n.snapshot_weightings.get("generators", pd.Series(1.0, index=n.snapshots))
    return weights.reindex(n.snapshots).fillna(1.0).astype(float)


def german_buses(n):
    if "country" in n.buses.columns:
        buses = n.buses.index[n.buses["country"].astype(str).eq("DE")]
    else:
        buses = n.buses.index[:0]
    if buses.empty:
        buses = n.buses.index[n.buses.index.astype(str).str.startswith("DE")]
    if buses.empty:
        raise ValueError("Keine deutschen Busse (country=DE oder DE-Präfix) gefunden.")
    return buses


def component_ids(df, buses):
    if df.empty or "bus" not in df.columns:
        return df.index[:0]
    return df.index[df["bus"].isin(buses)]


def component_series(n, component, ids, attribute="p"):
    frame = getattr(getattr(n, f"{component}_t"), attribute, pd.DataFrame())
    return frame.reindex(index=n.snapshots, columns=ids).fillna(0.0)


def load_series(n, ids):
    # p_set beschreibt die vorgegebene Nachfrage; p ist der Fallback für Netze
    # ohne diese Zeitreihe.
    for attribute in ("p_set", "p"):
        frame = getattr(n.loads_t, attribute, pd.DataFrame())
        if not frame.empty:
            return frame.reindex(index=n.snapshots, columns=ids).fillna(0.0)
    return pd.DataFrame(0.0, index=n.snapshots, columns=ids)


def german_prices(n, buses):
    price_by_bus = n.buses_t.marginal_price.reindex(index=n.snapshots, columns=buses)
    if price_by_bus.empty:
        raise ValueError("Das Netzwerk enthält keine buses_t.marginal_price-Zeitreihe.")

    load_ids = component_ids(n.loads, buses)
    load = load_series(n, load_ids)
    if load_ids.empty:
        weighted = price_by_bus.mean(axis=1)
    else:
        load_by_bus = load.T.groupby(n.loads.loc[load_ids, "bus"]).sum().T
        load_by_bus = load_by_bus.reindex(index=n.snapshots, columns=buses).fillna(0.0)
        total_load = load_by_bus.sum(axis=1)
        weights = load_by_bus.div(total_load.replace(0, np.nan), axis=0)
        weighted = price_by_bus.mul(weights).sum(axis=1, min_count=1)
        weighted = weighted.fillna(price_by_bus.mean(axis=1))

    return pd.DataFrame(
        {
            "price_eur_mwh": weighted,
            "price_unweighted_eur_mwh": price_by_bus.mean(axis=1),
        },
        index=n.snapshots,
    )


def count_runs(mask):
    values = mask.fillna(False).to_numpy(dtype=bool)
    if not len(values):
        return 0
    return int(np.count_nonzero(np.diff(values.astype(int), prepend=0) == 1))


def price_metrics(prices, hours, timezone="Europe/Berlin"):
    price = prices["price_eur_mwh"]
    weights = hours.reindex(price.index).fillna(1.0)
    valid = price.notna() & weights.gt(0)
    price = price[valid]
    weights = weights[valid]
    if price.empty:
        raise ValueError("Keine gültigen Strompreise für die Auswertung vorhanden.")

    total_hours = float(weights.sum())
    hour_index = local_hours(price.index, timezone)
    midday = pd.Series((hour_index >= 11) & (hour_index <= 15), index=price.index)
    evening = pd.Series((hour_index >= 17) & (hour_index <= 21), index=price.index)
    negative = price < 0
    negative_midday = negative & midday

    def duration(mask):
        return float(weights[mask.reindex(price.index).fillna(False)].sum())

    midday_hours = duration(midday)
    evening_hours = duration(evening)
    negative_hours = duration(negative)
    negative_midday_hours = duration(negative_midday)

    evening_hours_available = sorted(set(hour_index[evening]))
    if 19 in set(hour_index):
        peak_hour = 19
    elif evening_hours_available:
        peak_hour = min(evening_hours_available, key=lambda hour: abs(hour - 19))
    else:
        peak_hour = np.nan
    peak = (
        pd.Series(hour_index == peak_hour, index=price.index)
        if peak_hour == peak_hour
        else pd.Series(False, index=price.index)
    )

    return {
        "snapshot_count": int(len(price)),
        "time_resolution_hours": float(weights.median()),
        "total_hours": total_hours,
        "timezone": timezone,
        "price_mean_eur_mwh": float(np.average(price, weights=weights)),
        "price_median_eur_mwh": float(price.median()),
        "price_p95_eur_mwh": float(price.quantile(0.95)),
        "price_p99_eur_mwh": float(price.quantile(0.99)),
        "price_min_eur_mwh": float(price.min()),
        "price_max_eur_mwh": float(price.max()),
        "price_std_eur_mwh": float(price.std()),
        "negative_price_hours": negative_hours,
        "negative_price_pct": 100 * negative_hours / total_hours,
        "midday_hours": midday_hours,
        "midday_mean_eur_mwh": float(price[midday].mean()),
        "midday_min_eur_mwh": float(price[midday].min()),
        "negative_midday_hours": negative_midday_hours,
        "negative_midday_pct": (
            100 * negative_midday_hours / midday_hours if midday_hours else np.nan
        ),
        "negative_midday_periods": count_runs(negative_midday),
        "evening_hours": evening_hours,
        "evening_mean_eur_mwh": float(price[evening].mean()),
        "evening_max_eur_mwh": float(price[evening].max()),
        "evening_peak_hour": peak_hour,
        "evening_peak_mean_eur_mwh": float(price[peak].mean()),
        "evening_peak_max_eur_mwh": float(price[peak].max()),
        "hours_above_100": duration(price > 100),
        "hours_above_200": duration(price > 200),
    }


def capacity_tables(n, buses):
    tables = {}
    specifications = (
        ("generators", "p_nom", "p_nom_opt", "MW"),
        ("storage_units", "p_nom", "p_nom_opt", "MW"),
        ("stores", "e_nom", "e_nom_opt", "MWh"),
    )
    for component, nominal, optimal, unit in specifications:
        df = getattr(n, component)
        ids = component_ids(df, buses)
        if ids.empty:
            tables[component] = pd.DataFrame()
            continue
        selected = df.loc[ids]
        installed = (
            selected[nominal].fillna(0.0)
            if nominal in selected.columns
            else pd.Series(0.0, index=selected.index)
        )
        optimal_capacity = (
            selected[optimal].fillna(installed)
            if optimal in selected.columns
            else installed
        )
        table = (
            pd.DataFrame(
                {
                    "carrier": selected["carrier"].fillna("").astype(str),
                    "installed": installed,
                    "optimal": optimal_capacity,
                }
            )
            .groupby("carrier")
            .sum()
        )
        table["new_build"] = table["optimal"] - table["installed"]
        table["unit"] = unit
        tables[component] = table.sort_values("optimal", ascending=False)

    for component, nominal, optimal, unit in (
        ("lines", "s_nom", "s_nom_opt", "MW"),
        ("links", "p_nom", "p_nom_opt", "MW"),
    ):
        df = getattr(n, component)
        if df.empty:
            tables[component] = pd.DataFrame()
            continue
        selected = df.loc[df.bus0.isin(buses) | df.bus1.isin(buses)]
        if selected.empty:
            tables[component] = pd.DataFrame()
            continue
        installed = selected[nominal].fillna(0.0)
        optimal_capacity = (
            selected[optimal].fillna(installed) if optimal in selected else installed
        )
        table = (
            pd.DataFrame(
                {
                    "carrier": selected["carrier"].fillna("").astype(str),
                    "installed": installed,
                    "optimal": optimal_capacity,
                }
            )
            .groupby("carrier")
            .sum()
        )
        table["new_build"] = table["optimal"] - table["installed"]
        table["unit"] = unit
        tables[component] = table.sort_values("optimal", ascending=False)
    return tables


def generation_table(n, buses, hours):
    energies = []
    generator_ids = component_ids(n.generators, buses)
    if not generator_ids.empty:
        dispatch = component_series(n, "generators", generator_ids)
        energy = dispatch.mul(hours, axis=0).sum()
        energies.append(
            energy.groupby(n.generators.loc[generator_ids, "carrier"]).sum()
        )

    storage_ids = component_ids(n.storage_units, buses)
    if not storage_ids.empty:
        # Nur positive StorageUnit-Werte sind Abgabe; negative Werte sind Laden.
        dispatch = component_series(n, "storage_units", storage_ids).clip(lower=0)
        energy = dispatch.mul(hours, axis=0).sum()
        energies.append(
            energy.groupby(n.storage_units.loc[storage_ids, "carrier"]).sum()
        )

    if not energies:
        return pd.Series(dtype=float, name="energy_mwh")
    return (
        pd.concat(energies)
        .groupby(level=0)
        .sum()
        .sort_values(ascending=False)
        .rename("energy_mwh")
    )


def emissions_table(n, buses, hours):
    if "co2_emissions" not in n.carriers.columns:
        return pd.Series(dtype=float, name="co2_t")
    ids = component_ids(n.generators, buses)
    if ids.empty:
        return pd.Series(dtype=float, name="co2_t")

    selected = n.generators.loc[ids]
    factors = selected["carrier"].map(n.carriers["co2_emissions"]).fillna(0.0)
    efficiency = selected["efficiency"].replace(0, np.nan)
    factors = factors.div(efficiency).fillna(0.0)
    energy = component_series(n, "generators", ids).mul(hours, axis=0).sum()
    emissions = energy.mul(factors).groupby(selected["carrier"]).sum()
    return emissions.sort_values(ascending=False).rename("co2_t")


def grid_analysis(n, buses, hours):
    """Summarize line loading and expansion for the selected buses."""
    selected = n.lines.loc[n.lines.bus0.isin(buses) | n.lines.bus1.isin(buses)]
    if selected.empty:
        return {
            "grid_line_count": 0,
            "grid_max_line_loading_pct": np.nan,
            "grid_lines_above_90pct": 0,
            "grid_hours_above_90pct": 0.0,
            "grid_hours_above_100pct": 0.0,
            "grid_expansion_mw": 0.0,
        }, pd.DataFrame()

    installed = selected.s_nom.fillna(0.0)
    optimal = (
        selected.s_nom_opt.fillna(installed) if "s_nom_opt" in selected else installed
    )
    flow = n.lines_t.p0.reindex(index=n.snapshots, columns=selected.index).fillna(0.0)
    security = (
        selected.s_max_pu.fillna(1.0)
        if "s_max_pu" in selected
        else pd.Series(1.0, index=selected.index)
    )
    limit = optimal.mul(security).replace(0.0, np.nan)
    loading = flow.abs().div(limit, axis=1).replace([np.inf, -np.inf], np.nan)
    weights = hours.reindex(loading.index).fillna(1.0)
    above_90 = loading.ge(0.9)
    above_100 = loading.ge(1.0)
    total_hours = float(weights.sum())

    per_line = pd.DataFrame(
        {
            "installed_mw": installed,
            "optimal_mw": optimal,
            "expansion_mw": optimal - installed,
            "max_loading_pct": loading.max() * 100,
            "mean_loading_pct": loading.mul(weights, axis=0).sum() / total_hours * 100,
            "hours_above_90pct": above_90.mul(weights, axis=0).sum(),
            "hours_above_100pct": above_100.mul(weights, axis=0).sum(),
        }
    )
    metrics = {
        "grid_line_count": int(len(selected)),
        "grid_max_line_loading_pct": float(loading.max().max() * 100),
        "grid_lines_above_90pct": int((loading.max() >= 0.9).sum()),
        "grid_hours_above_90pct": float(above_90.any(axis=1).mul(weights).sum()),
        "grid_hours_above_100pct": float(above_100.any(axis=1).mul(weights).sum()),
        "grid_expansion_mw": float((optimal - installed).sum()),
    }
    return metrics, per_line


def renewable_analysis(n, buses, hours, load):
    """Calculate renewable curtailment and residual load for selected buses."""
    ids = component_ids(n.generators, buses)
    if not ids.empty:
        carriers = n.generators.loc[ids, "carrier"].astype(str)
        ids = ids[carriers.str.contains("solar|onwind|offwind", regex=True)]
    if ids.empty:
        return (
            {
                "de_renewable_curtailment_twh": 0.0,
                "de_renewable_curtailment_pct": np.nan,
                "de_residual_peak_mw": float(load.max()),
                "de_residual_mean_mw": float(
                    np.average(load, weights=hours.reindex(load.index).fillna(1.0))
                ),
            },
            load.rename("residual_load_mw"),
            pd.Series(dtype=float),
        )

    selected = n.generators.loc[ids]
    installed = selected.p_nom.fillna(0.0)
    optimal = (
        selected.p_nom_opt.fillna(installed) if "p_nom_opt" in selected else installed
    )
    dispatch = component_series(n, "generators", ids)
    availability = component_series(n, "generators", ids, "p_max_pu").mul(
        optimal, axis=1
    )
    curtailed = (availability - dispatch).clip(lower=0.0).fillna(0.0)
    weights = hours.reindex(dispatch.index).fillna(1.0)
    available_energy = float(availability.mul(weights, axis=0).sum().sum())
    curtailed_energy = float(curtailed.mul(weights, axis=0).sum().sum())
    residual = load.sub(dispatch.sum(axis=1), fill_value=0.0).rename("residual_load_mw")
    curtailment = curtailed.mul(weights, axis=0).sum().groupby(selected.carrier).sum()
    metrics = {
        "de_renewable_curtailment_twh": curtailed_energy / 1e6,
        "de_renewable_curtailment_pct": (
            100 * curtailed_energy / available_energy
            if available_energy > 0
            else np.nan
        ),
        "de_residual_peak_mw": float(residual.max()),
        "de_residual_mean_mw": float(np.average(residual, weights=weights)),
    }
    return metrics, residual, curtailment


def analyze_network(label, path, timezone="Europe/Berlin"):
    n = pypsa.Network(str(path))
    buses = german_buses(n)
    hours = snapshot_hours(n)
    prices = german_prices(n, buses)
    load_ids = component_ids(n.loads, buses)
    load = load_series(n, load_ids).sum(axis=1).rename("load_mw")
    capacities = capacity_tables(n, buses)
    generation = generation_table(n, buses, hours)
    emissions = emissions_table(n, buses, hours)
    grid_metrics, line_loading = grid_analysis(n, buses, hours)
    renewable_metrics, residual_load, curtailment = renewable_analysis(
        n, buses, hours, load
    )
    metrics = price_metrics(prices, hours, timezone)
    metrics.update(grid_metrics)
    metrics.update(renewable_metrics)

    load_energy_mwh = float(load.mul(hours, axis=0).sum())
    load_shedding_mwh = float(generation.get("load shedding", 0.0))
    constraints = getattr(n, "global_constraints", pd.DataFrame())
    dispatch_meta = n.meta.get("ac_dispatch", {}) if isinstance(n.meta, dict) else {}
    co2_shadow = (
        float(constraints.at["CO2Limit", "mu"])
        if "CO2Limit" in constraints.index and "mu" in constraints.columns
        else np.nan
    )
    metrics.update(
        {
            "de_bus_count": int(len(buses)),
            "de_load_twh": load_energy_mwh / 1e6,
            "de_peak_load_mw": float(load.max()),
            "de_generation_twh": float(generation.sum()) / 1e6,
            "de_load_shedding_twh": load_shedding_mwh / 1e6,
            "de_direct_co2_t": (
                float(emissions.sum()) if not emissions.empty else np.nan
            ),
            "co2_shadow_price": co2_shadow,
            "objective_eur": float(n.objective),
            "objective_constant_eur": float(getattr(n, "objective_constant", np.nan)),
            "solve_status": dispatch_meta.get("solve_status", ""),
            "solve_condition": dispatch_meta.get("solve_condition", ""),
            "dispatch_capacities_fixed": dispatch_meta.get("capacities_fixed", False),
        }
    )
    return {
        "label": label,
        "path": path,
        "timezone": timezone,
        "hours": hours,
        "prices": prices,
        "load": load,
        "residual_load": residual_load,
        "curtailment": curtailment,
        "line_loading": line_loading,
        "capacities": capacities,
        "generation": generation,
        "emissions": emissions,
        "system_capacity": n.statistics.installed_capacity(),
        "metrics": metrics,
    }


def export_result(result, output_dir):
    label = safe_label(result["label"])
    hours = result["hours"]

    prices = result["prices"].copy()
    prices["snapshot_hours"] = hours
    prices.to_csv(output_dir / f"prices_{label}.csv", index_label="snapshot")

    load = result["load"].to_frame()
    load["snapshot_hours"] = hours
    load.to_csv(output_dir / f"load_{label}.csv", index_label="snapshot")

    residual_load = result["residual_load"].to_frame()
    residual_load["snapshot_hours"] = hours
    residual_load.to_csv(
        output_dir / f"residual_load_{label}.csv", index_label="snapshot"
    )
    if not result["line_loading"].empty:
        result["line_loading"].to_csv(output_dir / f"line_loading_{label}.csv")
    if not result["curtailment"].empty:
        curtailment = result["curtailment"].rename("curtailed_mwh").to_frame()
        curtailment["curtailed_twh"] = curtailment["curtailed_mwh"] / 1e6
        curtailment.to_csv(output_dir / f"curtailment_{label}.csv")

    for component, table in result["capacities"].items():
        if not table.empty:
            table.to_csv(output_dir / f"capacity_{component}_{label}.csv")
    result["system_capacity"].to_csv(
        output_dir / f"system_installed_capacity_{label}.csv"
    )

    generation = result["generation"].to_frame()
    generation["energy_twh"] = generation["energy_mwh"] / 1e6
    generation.to_csv(output_dir / f"generation_{label}.csv")
    result["emissions"].to_frame().to_csv(output_dir / f"direct_co2_{label}.csv")


def daily_profile(series, timezone):
    """Average a time series by local hour."""
    return series.groupby(local_hours(series.index, timezone)).mean()


def export_comparison(results, output_dir):
    rows = []
    for result in results:
        row = {"scenario": result["label"], "network": str(result["path"])}
        row.update(result["metrics"])
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index("scenario")
    metrics.to_csv(output_dir / "price_metrics.csv")

    daily_prices = pd.DataFrame(
        {
            result["label"]: daily_profile(
                result["prices"]["price_eur_mwh"], result["timezone"]
            )
            for result in results
        }
    )
    daily_prices.to_csv(output_dir / "daily_price_profiles.csv", index_label="hour")

    daily_load = pd.DataFrame(
        {
            result["label"]: daily_profile(result["load"], result["timezone"])
            for result in results
        }
    )
    daily_load.to_csv(output_dir / "daily_load_profiles.csv", index_label="hour")
    return metrics


def make_plots(results, output_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib ist nicht installiert; Plots werden übersprungen.")
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    for result in results:
        series = result["prices"]["price_eur_mwh"]
        profile = daily_profile(series, result["timezone"])
        ax.plot(profile.index, profile.values, marker="o", label=result["label"])
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Stunde des Tages",
        ylabel="EUR/MWh",
        title="DE-Strompreis: durchschnittlicher Tagesgang",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "daily_price_profiles.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for result in results:
        series = result["prices"]["price_eur_mwh"].dropna().sort_values(ascending=False)
        weights = result["hours"].reindex(series.index)
        cumulative_hours = weights.cumsum()
        ax.plot(
            100 * cumulative_hours.values / cumulative_hours.iloc[-1],
            series.values,
            label=result["label"],
        )
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Anteil der betrachteten Stunden (%)",
        ylabel="EUR/MWh",
        title="DE-Strompreis: Preisdauerlinie",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "price_duration_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for result in results:
        profile = daily_profile(result["load"], result["timezone"])
        ax.plot(profile.index, profile.values, marker="o", label=result["label"])
    ax.set(
        xlabel="Stunde des Tages",
        ylabel="MW",
        title="DE-Gesamtlast: durchschnittlicher Tagesgang",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "daily_load_profiles.png", dpi=150)
    plt.close(fig)

    for result in results:
        capacity = result["capacities"]["generators"].get(
            "optimal", pd.Series(dtype=float)
        )
        capacity = capacity.drop(labels=["load shedding"], errors="ignore") / 1e3
        generation = (
            result["generation"].drop(labels=["load shedding"], errors="ignore") / 1e6
        )
        if capacity.empty and generation.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        if not capacity.empty:
            capacity.plot.bar(ax=axes[0])
        axes[0].set(ylabel="GW", title="DE-Generatorkapazität (ohne Load Shedding)")
        if not generation.empty:
            generation.plot.bar(ax=axes[1])
        axes[1].set(ylabel="TWh", title="DE-Erzeugung (ohne Load Shedding)")
        fig.suptitle(result["label"])
        fig.tight_layout()
        fig.savefig(
            output_dir / f"capacity_generation_{safe_label(result['label'])}.png",
            dpi=150,
        )
        plt.close(fig)


def print_result(result):
    metrics = result["metrics"]
    print(f"\n=== {result['label']} ===")
    print(f"Netzwerk: {result['path']}")
    print(
        f"DE-Busse: {metrics['de_bus_count']}; Zeitschritte: {metrics['snapshot_count']}"
    )
    print(f"Zeitauflösung: {metrics['time_resolution_hours']:g} h pro Zeitschritt")
    print(f"Systemkosten (gesamtes Modell): {metrics['objective_eur']:.2f} EUR")
    print(
        f"DE-Last: {metrics['de_load_twh']:.3f} TWh; Spitze: {metrics['de_peak_load_mw']:.2f} MW"
    )
    print(
        f"DE-Erzeugung inklusive Load Shedding: {metrics['de_generation_twh']:.3f} TWh"
    )
    print(f"DE-Load-Shedding: {metrics['de_load_shedding_twh']:.6f} TWh")
    print(
        f"Residuallast-Spitze: {metrics['de_residual_peak_mw']:.2f} MW; "
        f"EE-Abregelung: {metrics['de_renewable_curtailment_twh']:.6f} TWh"
    )
    print(
        f"Maximale Leitungsauslastung: {metrics['grid_max_line_loading_pct']:.2f} %; "
        f"Stunden über 90 %: {metrics['grid_hours_above_90pct']:.2f}"
    )
    print(f"Leitungsausbau gesamt: {metrics['grid_expansion_mw']:.2f} MW")
    if metrics["solve_status"]:
        print(
            f"Solve: {metrics['solve_status']}/{metrics['solve_condition']}; "
            f"Kapazitäten fixiert: {metrics['dispatch_capacities_fixed']}"
        )
    print(
        f"Direkte DE-CO2-Emissionen der Generatoren: {metrics['de_direct_co2_t']:.2f} t"
    )
    print(
        f"CO2-Schattenpreis (falls CO2Limit vorhanden): {metrics['co2_shadow_price']}"
    )

    print("\nPreis-Kennzahlen (lastgewichteter DE-Preis):")
    keys = [
        "price_mean_eur_mwh",
        "price_min_eur_mwh",
        "price_max_eur_mwh",
        "negative_price_hours",
        "negative_price_pct",
        "negative_midday_hours",
        "negative_midday_pct",
        "negative_midday_periods",
        "evening_mean_eur_mwh",
        "evening_max_eur_mwh",
        "evening_peak_hour",
        "evening_peak_mean_eur_mwh",
        "evening_peak_max_eur_mwh",
    ]
    print(pd.Series({key: metrics[key] for key in keys}).round(3).to_string())
    peak_hour = metrics["evening_peak_hour"]
    if pd.isna(peak_hour):
        print("Hinweis: 19 Uhr ist im betrachteten Zeitraum nicht enthalten.")
    elif peak_hour != 19:
        print(
            "Hinweis: 19 Uhr ist in dieser Zeitauflösung nicht enthalten; "
            f"als Abend-Proxy wird {peak_hour:g} Uhr verwendet."
        )

    print("\nDE-Generatorkapazitäten (MW):")
    print(result["capacities"]["generators"].round(2).to_string())
    print("\nDE-Erzeugung nach Carrier (TWh):")
    print((result["generation"] / 1e6).round(4).to_string())


def main():
    args = parse_args()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = args.networks or [f"base={DEFAULT_NETWORK}"]
    try:
        networks = [parse_network(value) for value in values]
    except ValueError as error:
        raise SystemExit(str(error)) from error
    labels = [label for label, _ in networks]
    if len(labels) != len(set(labels)):
        raise SystemExit("Die Szenario-Labels müssen eindeutig sein.")

    results = []
    for label, path in networks:
        if not path.exists():
            raise SystemExit(f"Netzwerkdatei nicht gefunden: {path}")
        result = analyze_network(label, path, args.timezone)
        results.append(result)
        export_result(result, output_dir)
        print_result(result)

    metrics = export_comparison(results, output_dir)
    print("\n=== Szenarienvergleich ===")
    print(metrics.T.round(3).to_string())
    if not args.no_plots:
        make_plots(results, output_dir)
    print(f"\nCSV-Dateien und Plots: {output_dir}")
    if len(results) < 2:
        print(
            "Für die AC-Hypothese wird mindestens ein Baseline-Netzwerk und "
            "ein AC-Szenario benötigt; ein einzelnes Netz zeigt nur den Ist-Zustand."
        )


if __name__ == "__main__":
    main()
