<!--
SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors

SPDX-License-Identifier: AGPL-3.0-or-later
-->
# Seminararbeit: Klimaanlagen-Ausbau & Strompreise in Deutschland

Branch: `air_conditioning_germany`

## Projektziel
Auswirkungen zunehmenden Klimaanlageneinsatzes auf Strompreise in Deutschland mittels PyPSA-Earth.
Hypothese: AC dämpft negative Mittagspreise (PV-Zeiten), verschärft aber abendliche Preisspitzen (~19h).

## Bereits umgesetzt (Commit 36046db1)

| Datei | Änderung |
|---|---|
| `scripts/build_demand_profiles.py` | `add_ac_demand()` – AC-Zusatzlast via ERA5-Temperatur pro Bus, Cooling Degree Hours, Pop-Verteilung |
| `scripts/cluster_network.py` | linopy 0.9.x MultiIndex-Fix |
| `scripts/Own_scripts/results.py` | Basis-Analyse gelöster Netze |
| `config.default.yaml` | `countries: ["DE"]`, `opts: [Co2L-4H]` |

## ⚠️ To-dos / Aufräumen

1. **`nohup.out` entfernen** – versehentlich committet (enthält Gurobi-Lizenzfehler-Logs)
2. **`config.yaml` anlegen**: `cp config.default.yaml config.yaml`
3. **AC-Block in `config.yaml`** unter `load_options.ac` eintragen (siehe unten)
4. **Länderfrage klären**: Projektbeschreibung sagt DE + Nachbarn, Config hat nur `["DE"]` → in `config.yaml` auf `["DE","FR","PL","NL","CZ","AT","CH","DK","BE","LU"]` erweitern?
5. **Solver**: `solving.solver.name` auf `highs` statt `gurobi` (Gurobi-Lizenz fehlerhaft, siehe nohup.out)

## AC-Konfiguration (in config.default.yaml unter load_options)

```yaml
load_options:
  source: "gegis"
  weather_year: 2013
  prediction_year: 2030
  scale: 1
  ac:
    enable: true
    countries: ["DE"]                        # räumlicher Geltungsbereich der AC-Zusatzlast
    cutout: "cutouts/cutout-2013-era5.nc"   # ERA5-Cutout mit Temperatur
    t_set: 297.15                            # K Einschaltschwelle (24 °C)
    target_share: 0.35                       # AC-Durchdringung Szenario (0.19/0.35/0.90)
    baseline_share: 0.19                     # Status quo
    peak_gw_per_pp: 0.809                    # kalibriert: 12.944 GW / 16 pp = 0.809 GW/pp
    # ODER physikalisch statt peak_gw_per_pp:
    # persons_per_hh: 2.0
    # p_device: 1.5                          # kW pro Gerät
```

## Szenarien

| Label | target_share | Jahr |
|---|---|---|
| base | 0.19 | 2030 / 2050 |
| ac35 | 0.35 | 2030 / 2050 |
| ac90 | 0.90 | 2030 / 2050 |

## Workflow

```bash
conda activate pypsa-earth
cp config.default.yaml config.yaml       # dann config.yaml editieren
snakemake -n solve_all_networks          # Dry-Run
snakemake -j 4 solve_all_networks         # Lauf
python scripts/Own_scripts/results.py    # Basis-Analyse
```

## Analyse-Skripte (ergänzend, uncommitted)

- `scripts/analyze_electricity_prices.py` – Strompreise, negative Mittagspreise, Abendpeaks
- `scripts/plot_scenario_comparison.py` – Szenarien-Plots
