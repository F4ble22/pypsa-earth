#!/usr/bin/env bash
# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# ============================================================
# Orchestriert PyPSA-Earth AC-Szenarien für Deutschland
# Vorgehen: config.yaml -> ac.target_share variieren -> Lauf -> Analyse
# Szenarien: target_share {0.19, 0.35, 0.90} x planning_horizons {2030, 2050}
# ============================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

ANALYZE_SCRIPT="scripts/analyze_electricity_prices.py"
PLOT_SCRIPT="scripts/plot_scenario_comparison.py"
RESULTS_DIR="results/analysis"
mkdir -p "$RESULTS_DIR"

# AC-Durchdringungsgrade als Szenarien
SHARES=(0.19 0.35 0.90)

NETWORK_LABELS=()

for share in "${SHARES[@]}"; do
    label="ac${share//./}"
    echo ""
    echo "=== Szenario: target_share=${share} (Label: ${label}) ==="

    # target_share in config.yaml setzen
    sed -i.bak "s/target_share: .*/target_share: ${share} # AC-Durchdringung Szenario/" config.yaml

    # Snakemake-Lauf mit geänderter Config
    # snakemake -j 4 solve_all_networks

    # Netzwerk finden und für Analyse vormerken
    for f in results/networks/elec_s_*.nc; do
        [ -e "$f" ] || continue
        NETWORK_LABELS+=("${label}=${f}")
        echo "Netzwerk: $f"
        break
    done
done

# Ursprüngliche config.yaml wiederherstellen
mv config.yaml.bak config.yaml 2>/dev/null || true

# Analyse
if [ ${#NETWORK_LABELS[@]} -gt 0 ]; then
    echo ""
    echo "=== Strompreisanalyse ==="
    python "$ANALYZE_SCRIPT" --networks "${NETWORK_LABELS[@]}" --output-dir "$RESULTS_DIR" --plot
    python "$PLOT_SCRIPT" --analysis-dir "$RESULTS_DIR"
else
    echo "Keine Netzwerke gefunden. Bitte zuerst Snakemake-Läufe ausführen:"
    echo "  snakemake -j 4 solve_all_networks"
fi
