<!--
SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors

SPDX-License-Identifier: AGPL-3.0-or-later
-->
# Seminararbeit: Klimaanlagen-Ausbau & Strompreise in Deutschland

## Ziel und Studiendesign

Der Workflow untersucht die langfristigen Auswirkungen steigender AC-Durchdringung in Deutschland auf Strompreise, Erzeugung, Speicher und Übertragungsnetz. Er arbeitet in zwei Stufen:

1. **Jährlicher Kapazitätsausbau je Szenario:** volle Weather- und Lastjahre, standardmäßig 20 Cluster und `Co2L-6h`. Erzeuger, Speicher sowie AC-/DC-Leitungen werden nach den Einstellungen in `config.default.yaml` optimiert.
2. **Stündlicher Sommer-Dispatch:** standardmäßig Juli 2013. Die optimalen Jahreskapazitäten werden auf das stündliche Netz übertragen und für Generator, StorageUnit, Store, Line und Link fixiert. Erst danach wird der Zielzeitraum optimiert.

Dadurch werden annualisierte Investitionskosten weiterhin auf Basis eines Jahres bewertet, während Preise und Engpässe stündlich analysiert werden. Ein alleiniger Monatslauf mit frei optimierten Jahresinvestitionen wäre nicht äquivalent.

## Schnellstart

Voraussetzungen sind die Projektumgebung aus `pixi.toml`, die erforderlichen Datenbundles und ein Cutout für das konfigurierte Weather-Jahr. Die Szenarien laufen sequenziell, damit Vorverarbeitungsergebnisse wiederverwendet werden und der RAM-Bedarf nicht mit der Szenariozahl skaliert.

```bash
# Alle Befehle und Zielpfade ohne Berechnung anzeigen
python scripts/run_ac_workflow.py --dry-run --include-optional

# Basis 19 %, AC 35 % und AC 50 %
python scripts/run_ac_workflow.py --cores 4 --solver-threads 8

# Zusätzlich AC 40 % und AC 45 %
python scripts/run_ac_workflow.py --include-optional --cores 4 --solver-threads 8

# Nur die jährlichen Ausbau-Stufen
python scripts/run_ac_workflow.py --annual-only

# Nach einem Abbruch fortsetzen, sofern Konfiguration und Szenarien unverändert sind
python scripts/run_ac_workflow.py --resume --cores 4 --solver-threads 8
```

Der bisherige Einstieg `scripts/run_ac_scenarios.sh` ruft denselben Python-Runner auf. Eigene Overrides können mehrfach mit `--configfile` übergeben werden; ohne Angabe wird eine vorhandene `config.yaml` gelesen, sonst gelten die Defaults.

## Szenarien

`target_share` ist die absolute AC-Durchdringung. Die Zusatzlast skaliert mit der Differenz zur Basis und mit `peak_gw_per_pp`.

| Label | target_share | Ausbau gegenüber Basis | Implizierte zusätzliche Spitzenslast im modellierten Zeitraum |
|---|---:|---:|---:|
| `base` | 0.19 | 0 Prozentpunkte | 0 GW |
| `ac35` | 0.35 | +16 Prozentpunkte | 12,94 GW |
| `ac40` | 0.40 | +21 Prozentpunkte | 16,99 GW |
| `ac45` | 0.45 | +26 Prozentpunkte | 21,03 GW |
| `ac50` | 0.50 | +31 Prozentpunkte | 25,08 GW |

Die Basis muss in der Szenarioliste enthalten sein und wird immer zuerst gerechnet. Ihr Busmap wird anschließend für alle anderen Szenarien wiederverwendet. Dadurch bleiben Netztopologie und räumliche Aggregation vergleichbar.

## Wichtige Einstellungen

Alle Defaults stehen unter `ac_workflow` in `config.default.yaml`:

```yaml
ac_workflow:
  study_name: "de-cooling-2030"
  shares: [0.19, 0.35, 0.50]
  optional_shares: [0.40, 0.45]
  planning_horizon: 2030
  solver_threads: 4
  analysis_timezone: "Europe/Berlin"
  annual:
    clusters: "min"
    ll: "copt"
    opts: "Co2L-6h"
    snapshots:
      start: "2013-01-01"
      end: "2014-01-01"
      inclusive: "left"
    overrides: {}
  dispatch:
    start: "2013-07-01"
    end: "2013-08-01"
    inclusive: "left"
  clustering:
    focus_weights:
      DE: 0.5
    n_init: 20
    max_iter: 1000
    tol: 0.0001
    random_state: 0
```

- `scenario.opts` steuert beim Strommodell die zeitliche Auflösung. `scenario.sopts` ist nur für sektorgekoppelte Läufe relevant.
- `annual.clusters: "min"` lässt PyPSA-Earth die minimale Clusterzahl aus dem tatsächlichen Netz bestimmen. Bei deinem aktuellen Netz sind das 47 Cluster. Für finale Netzaussagen kannst du stattdessen eine höhere positive Ganzzahl setzen; `annual.opts` bleibt ein Screening-Default.
- `clustering.focus_weights` soll 50 % der Cluster für Deutschland reservieren. Bei `min` erhält jedoch jede Land-/Subnetz-Gruppe genau einen Cluster; die 50-%-Verteilung ist daher nicht garantiert. Für eine gezielte Deutschland-Vertiefung ist eine höhere numerische Clusterzahl erforderlich.
- `n_init`, `max_iter` und `tol` reduzieren die K-Means-Vorverarbeitung. Sie werden aus `ac_workflow.clustering` in die eigentliche Clustering-Konfiguration übernommen.
- `solver_threads` setzt die Threads des ausgewählten Solver-Presets. `--cores` steuert dagegen die Parallelität von Snakemake. Beide Werte sollten anhand eines einzelnen Laufs und des verfügbaren RAM bestimmt werden.
- `annual.overrides` erlaubt zusätzliche Deep-Merged-Overrides, beispielsweise eine reduzierte Speicherauswahl für ein Screening. Kritische Angaben wie Run-Name, Szenariojahr, Snapshots, Clusterzahl und Baseline-Durchdringung werden anschließend vom Runner wieder auf die Workflow-Werte gesetzt.

Beispiel für eine optionale Screening-Reduktion:

```yaml
ac_workflow:
  annual:
    overrides:
      electricity:
        extendable_carriers:
          Store: [battery]
```

Eine solche Reduktion verändert den Technologieumfang und sollte nicht stillschweigend mit einem vollen Final-Lauf verglichen werden.

## AC-Tagesprofil und Zeitzone

Standardmäßig wird die AC-Last ausschließlich aus Cooling Degree Hours und Bevölkerung abgeleitet. Ein optionales Nutzungsprofil kann stündliche Faktoren in deutscher Lokalzeit anwenden:

```yaml
load_options:
  ac:
    timezone: "Europe/Berlin"
    usage_profile:
      enabled: true
      hourly_factors:
        7: 0.8
        8: 0.7
        17: 1.2
        18: 1.4
        19: 1.5
        20: 1.3
        21: 1.1
```

Nicht aufgeführte Stunden erhalten den Faktor 1. Alternativ sind 24 Werte als Liste möglich. Die Faktoren müssen endlich und nichtnegativ sein. Sie werden vor der Normierung angewendet; die kalibrierte maximale Zusatzlast bleibt daher erhalten, aber ihr zeitlicher Verlauf ändert sich. Das Profil ist eine zusätzliche Annahme und sollte als Sensitivität gekennzeichnet werden.

Naive Snapshots werden als UTC interpretiert. Preiskennzahlen und tägliche Profile verwenden standardmäßig `Europe/Berlin`; im Juli entspricht 17 UTC beispielsweise 19 Uhr deutscher Sommerzeit.

## Wiederverwendung und Dispatch

Der Runner verwendet für alle Szenarien denselben `run.name`. Snakemake baut daher nur die von `target_share` abhängigen Schritte neu auf. Cutouts, OSM-Daten, Shapes, Basisnetz und Erneuerbarenprofile bleiben erhalten. Nach der Basis werden der erzeugte Busmap und sein konfigurierbarer Pfad `clustering.custom_busmap_path` für alle folgenden Szenarien verwendet.

Für den Dispatch werden drei archivierte Netze kombiniert:

- das stündliche Netz vor `prepare_network` für die vollen Stundenprofile,
- das vorbereitete Jahresnetz für statische Einstellungen und globale Constraints,
- das gelöste Jahresnetz für die optimalen Kapazitäten.

Statische Komponenten, die erst in `prepare_network` entstehen (beispielsweise zusätzliche Carrier oder globale Constraints), werden aus dem Jahresnetz übernommen. Nur fehlende dynamische Profile lösen einen Fehler aus.

Das ist notwendig, weil das gelöste 6h-Netz die ursprünglichen Stundenprofile nicht mehr enthält. `CO2Limit` und `GasLimit` werden mit dem Verhältnis der Dispatch- zu Jahresstunden skaliert. Der Dispatch bricht bei einem nicht optimalen Solve-Status ab.

## Ergebnisse

Alles liegt unter `results/ac-workflow/<study_name>/`:

```text
manifest.yaml
work/busmap.csv
scenarios/<label>/config.yaml
scenarios/<label>/annual/{hourly,prepared,solved}.nc
scenarios/<label>/annual/{busmap.csv,solver.log,benchmark.txt}
scenarios/<label>/dispatch/{prepared,solved}.nc
scenarios/<label>/dispatch/solver.log
analysis/
```

Die Auswertung `scripts/Own_scripts/results.py` exportiert unter anderem:

- lastgewichtete deutsche Strompreise, negative Stunden, Mittag- und Abendkennzahlen,
- Last, Residuallast, Erzeugung, direkte CO₂-Emissionen und Load-Shedding,
- Generator-, Speicher-, Linien- und Link-Kapazitäten,
- Leitungsauslastung, Engpassstunden und Leitungsausbau,
- Erneuerbaren-Abregelung,
- Solve-Status und die Information, ob Dispatch-Kapazitäten fixiert wurden.

`--resume` prüft einen Fingerabdruck aus Basiskonfiguration und effektiver Szenarioliste. Bei Änderungen ist ein neuer `study_name` oder ein Lauf ohne `--resume` erforderlich.

## Tests

```bash
python -m unittest -v \
  test.test_ac_utils \
  test.test_ac_demand \
  test.test_run_ac_workflow \
  test.test_prepare_ac_dispatch \
  test.test_results \
  test.test_extract_config_snippets
```

Die Tests umfassen Zeitzonen, AC-Last und kalibrierte Spitzen, Runner-Pfade, NetCDF-Roundtrips, Kapazitätsfixierung, Netzkennzahlen, Config-Snippets sowie einen kleinen HiGHS-Dispatch.
