# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import copy
import hashlib
import math
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base, override):
    """Recursively merge configuration mappings without mutating the inputs."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def read_yaml(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream) or {}


def write_yaml(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        yaml.safe_dump(data, stream, sort_keys=False)


def load_base_config(repo_root, configfiles):
    """Load project defaults, solver defaults and user configuration overrides."""
    repo_root = Path(repo_root)
    config = read_yaml(repo_root / "config.default.yaml")
    config = deep_merge(config, read_yaml(repo_root / "configs/solving.default.yaml"))
    for configfile in configfiles:
        configfile = Path(configfile)
        if not configfile.is_absolute():
            configfile = repo_root / configfile
        config = deep_merge(config, read_yaml(configfile))
    return config


def scenario_label(share, baseline_share):
    if math.isclose(share, baseline_share, abs_tol=1e-12):
        return "base"
    percentage = share * 100
    if math.isclose(percentage, round(percentage), abs_tol=1e-12):
        return f"ac{int(round(percentage)):02d}"
    return f"ac{percentage:g}".replace(".", "p")


def normalize_shares(shares, baseline_share):
    """Validate, deduplicate and sort shares with the baseline first."""
    if not shares:
        raise ValueError("At least one AC scenario share is required.")
    baseline_share = float(baseline_share)
    shares = [float(share) for share in shares]
    if not math.isfinite(baseline_share) or not 0 <= baseline_share <= 1:
        raise ValueError("The AC baseline_share must be finite and between 0 and 1.")
    if any(not math.isfinite(share) or not 0 <= share <= 1 for share in shares):
        raise ValueError("AC scenario shares must be finite and between 0 and 1.")
    if not any(math.isclose(share, baseline_share, abs_tol=1e-12) for share in shares):
        raise ValueError(
            "The AC baseline_share must be included in the scenario shares."
        )

    unique = [baseline_share]
    for share in sorted(shares):
        if math.isclose(share, baseline_share, abs_tol=1e-12):
            continue
        if not any(math.isclose(share, existing, abs_tol=1e-12) for existing in unique):
            unique.append(share)
    labels = [scenario_label(share, baseline_share) for share in unique]
    if len(labels) != len(set(labels)):
        raise ValueError("AC scenario labels must be unique.")
    return unique


def study_paths(repo_root, study_name):
    if (
        not study_name
        or study_name in {".", ".."}
        or any(char in study_name for char in "/\\")
    ):
        raise ValueError("study_name must be a non-empty name without path separators.")
    root = Path(repo_root) / "results" / "ac-workflow" / study_name
    return {
        "root": root,
        "work": root / "work",
        "busmap": root / "work" / "busmap.csv",
        "manifest": root / "manifest.yaml",
        "analysis": root / "analysis",
        "shared_run_name": f"ac-workflow/{study_name}/shared",
    }


def normalize_clusters(value):
    """Return a positive cluster count or the automatic ``min`` wildcard."""
    if isinstance(value, str) and value.strip() == "min":
        return "min"
    try:
        clusters = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "ac_workflow.annual.clusters must be a positive integer or 'min'."
        ) from error
    if clusters < 1:
        raise ValueError(
            "ac_workflow.annual.clusters must be a positive integer or 'min'."
        )
    return clusters


def build_scenario_config(
    base_config, share, paths, custom_busmap, solver_threads=None
):
    """Create an annual scenario config with a shared workflow identity."""
    workflow = base_config["ac_workflow"]
    annual = workflow["annual"]
    clusters = normalize_clusters(annual["clusters"])
    config = deep_merge(base_config, annual.get("overrides") or {})
    config["run"]["name"] = paths["shared_run_name"]
    config["run"]["shared_cutouts"] = True
    config["scenario"]["simpl"] = [""]
    config["scenario"]["ll"] = [str(annual["ll"])]
    config["scenario"]["clusters"] = [clusters]
    config["scenario"]["opts"] = [str(annual["opts"])]
    config["scenario"]["planning_horizons"] = [int(workflow["planning_horizon"])]
    config["snapshots"] = copy.deepcopy(annual["snapshots"])
    config["load_options"]["ac"]["enable"] = True
    config["load_options"]["ac"]["baseline_share"] = base_config["load_options"]["ac"][
        "baseline_share"
    ]
    config["load_options"]["ac"]["target_share"] = float(share)
    config["enable"]["custom_busmap"] = bool(custom_busmap)
    config["clustering"]["custom_busmap_path"] = str(paths["busmap"].resolve())
    config["clustering"]["focus_weights"] = copy.deepcopy(
        workflow["clustering"].get("focus_weights") or False
    )
    for key in ("n_init", "max_iter", "tol", "random_state"):
        if key in workflow["clustering"]:
            config["clustering"]["cluster_network"][key] = workflow["clustering"][key]

    threads = (
        solver_threads if solver_threads is not None else workflow.get("solver_threads")
    )
    if threads is not None:
        if int(threads) < 1:
            raise ValueError("solver_threads must be a positive integer.")
        preset = config["solving"]["solver"].get("options")
        if preset:
            config["solving"]["solver_options"][preset]["threads"] = int(threads)
    return config


def network_paths(repo_root, config):
    """Return the Snakemake input and output paths for a scenario config."""
    repo_root = Path(repo_root)
    scenario = config["scenario"]
    simpl = str(scenario["simpl"][0])
    clusters = str(scenario["clusters"][0])
    ll = str(scenario["ll"][0])
    opts = str(scenario["opts"][0])
    year = str(scenario["planning_horizons"][0])
    run_name = Path(config["run"]["name"])
    stem = f"elec_s{simpl}_{clusters}_ec_l{ll}_{opts}_{year}.nc"
    plain_stem = stem[:-3]
    return {
        "hourly": repo_root
        / "networks"
        / run_name
        / f"elec_s{simpl}_{clusters}_ec_{year}.nc",
        "prepared": repo_root / "networks" / run_name / stem,
        "solved": repo_root / "results" / run_name / "networks" / stem,
        "busmap": repo_root
        / "resources"
        / run_name
        / "bus_regions"
        / f"busmap_elec_s{simpl}_{clusters}.csv",
        "solver_log": repo_root
        / "logs"
        / run_name
        / "solve_network"
        / f"{plain_stem}_solver.log",
        "benchmark": repo_root / "benchmarks" / run_name / "solve_network" / plain_stem,
    }


def run_command(command, repo_root, dry_run=False):
    printable = shlex.join([str(part) for part in command])
    print(f"+ {printable}", flush=True)
    if dry_run:
        return
    try:
        subprocess.run(
            [str(part) for part in command],
            cwd=repo_root,
            check=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(f"Executable not found: {command[0]}") from error


def snakemake_command(configfile, cores):
    """Build a Snakemake command with the target outside variadic options."""
    return [
        "snakemake",
        "solve_all_networks",
        "--configfile",
        configfile,
        "--cores",
        cores,
        "--rerun-triggers",
        "mtime",
        "params",
        "input",
        "code",
    ]


def copy_required(source, destination, dry_run=False):
    source = Path(source)
    destination = Path(destination)
    if dry_run:
        print(f"archive {source} -> {destination}")
        return
    if not source.exists():
        raise FileNotFoundError(f"Required workflow output is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_optional(source, destination):
    if Path(source).exists():
        shutil.copy2(source, destination)


def config_fingerprint(config):
    serialized = yaml.safe_dump(config, sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run annual AC capacity expansion followed by hourly summer dispatch."
    )
    parser.add_argument("--configfile", action="append", default=[])
    parser.add_argument("--study-name")
    parser.add_argument("--shares", nargs="+", type=float)
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--solver-threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--annual-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main():
    """Run annual and dispatch stages for all configured AC scenarios."""
    args = parse_args()
    if args.cores < 1 or (args.solver_threads is not None and args.solver_threads < 1):
        raise SystemExit("cores and solver-threads must be positive integers.")

    configfiles = args.configfile
    if not configfiles and (ROOT / "config.yaml").exists():
        configfiles = [str(ROOT / "config.yaml")]
    base_config = load_base_config(ROOT, configfiles)
    workflow = base_config["ac_workflow"]
    if args.study_name:
        workflow["study_name"] = args.study_name
    if args.solver_threads is not None:
        workflow["solver_threads"] = args.solver_threads
    if (
        workflow.get("solver_threads") is not None
        and int(workflow["solver_threads"]) < 1
    ):
        raise SystemExit("solver_threads must be a positive integer.")

    shares = args.shares or list(workflow["shares"])
    if args.include_optional and not args.shares:
        shares.extend(workflow.get("optional_shares", []))
    baseline_share = float(base_config["load_options"]["ac"]["baseline_share"])
    shares = normalize_shares(shares, baseline_share)
    paths = study_paths(ROOT, workflow["study_name"])
    fingerprint = config_fingerprint({"base_config": base_config, "shares": shares})

    if args.resume and paths["manifest"].exists() and not args.dry_run:
        manifest = read_yaml(paths["manifest"])
        if manifest.get("base_fingerprint") != fingerprint:
            raise SystemExit(
                "Resume refused: the base configuration changed. Use a new study-name "
                "or rerun without --resume."
            )

    if not args.dry_run:
        write_yaml(
            paths["manifest"],
            {
                "study_name": workflow["study_name"],
                "base_fingerprint": fingerprint,
                "baseline_share": baseline_share,
                "shares": shares,
                "annual": workflow["annual"],
                "dispatch": workflow["dispatch"],
                "annual_only": args.annual_only,
                "status": "running",
            },
        )

    dispatch_networks = []
    manifest_scenarios = []
    busmap_available = paths["busmap"].exists()
    for share in shares:
        label = scenario_label(share, baseline_share)
        scenario_dir = paths["root"] / "scenarios" / label
        annual_dir = scenario_dir / "annual"
        dispatch_dir = scenario_dir / "dispatch"
        scenario_config_path = scenario_dir / "config.yaml"
        annual_files = {
            "hourly": annual_dir / "hourly.nc",
            "prepared": annual_dir / "prepared.nc",
            "solved": annual_dir / "solved.nc",
            "busmap": annual_dir / "busmap.csv",
        }
        config = build_scenario_config(
            base_config,
            share,
            paths,
            custom_busmap=busmap_available,
            solver_threads=args.solver_threads,
        )
        source_paths = network_paths(ROOT, config)
        annual_ready = all(path.exists() for path in annual_files.values())

        if args.resume and annual_ready:
            print(f"Skip annual stage for {label}; archived outputs found.")
        else:
            if not args.dry_run:
                write_yaml(scenario_config_path, config)
            run_command(
                snakemake_command(scenario_config_path, args.cores),
                ROOT,
                args.dry_run,
            )
            for key, source_key in (
                ("hourly", "hourly"),
                ("prepared", "prepared"),
                ("solved", "solved"),
                ("busmap", "busmap"),
            ):
                copy_required(
                    source_paths[source_key],
                    annual_files[key],
                    args.dry_run,
                )
            if not args.dry_run:
                copy_optional(source_paths["solver_log"], annual_dir / "solver.log")
                copy_optional(source_paths["benchmark"], annual_dir / "benchmark.txt")

        if not scenario_config_path.exists() and not args.dry_run:
            write_yaml(scenario_config_path, config)
        if not paths["busmap"].exists() and not args.dry_run:
            copy_required(annual_files["busmap"], paths["busmap"])
        busmap_available = True

        dispatch_path = dispatch_dir / "solved.nc"
        dispatch_networks.append((label, dispatch_path))
        manifest_scenarios.append(
            {
                "label": label,
                "target_share": share,
                "config": str(scenario_config_path.relative_to(ROOT)),
                "annual": {
                    key: str(path.relative_to(ROOT))
                    for key, path in annual_files.items()
                },
                "dispatch": str(dispatch_path.relative_to(ROOT)),
            }
        )
        if args.annual_only:
            continue

        dispatch_ready = args.resume and dispatch_path.exists()
        if dispatch_ready:
            print(f"Skip dispatch stage for {label}; archived output found.")
            continue
        run_command(
            [
                sys.executable,
                ROOT / "scripts" / "prepare_ac_dispatch.py",
                "--annual-prepared",
                annual_files["prepared"],
                "--hourly-network",
                annual_files["hourly"],
                "--annual-solved",
                annual_files["solved"],
                "--configfile",
                scenario_config_path,
                "--output",
                dispatch_path,
                "--prepared-output",
                dispatch_dir / "prepared.nc",
                "--solver-log",
                dispatch_dir / "solver.log",
                "--start",
                workflow["dispatch"]["start"],
                "--end",
                workflow["dispatch"]["end"],
                "--inclusive",
                workflow["dispatch"].get("inclusive", "left"),
            ],
            ROOT,
            args.dry_run,
        )

    if not args.annual_only:
        analysis_command = [
            sys.executable,
            ROOT / "scripts" / "Own_scripts" / "results.py",
            "--networks",
        ]
        analysis_command.extend(f"{label}={path}" for label, path in dispatch_networks)
        analysis_command.extend(
            [
                "--output-dir",
                paths["analysis"],
                "--timezone",
                workflow.get("analysis_timezone", "Europe/Berlin"),
            ]
        )
        if args.no_plots:
            analysis_command.append("--no-plots")
        run_command(analysis_command, ROOT, args.dry_run)

    if not args.dry_run:
        write_yaml(
            paths["manifest"],
            {
                "study_name": workflow["study_name"],
                "base_fingerprint": fingerprint,
                "baseline_share": baseline_share,
                "shares": shares,
                "annual": workflow["annual"],
                "dispatch": workflow["dispatch"],
                "annual_only": args.annual_only,
                "status": "complete",
                "scenarios": manifest_scenarios,
            },
        )
    print(f"Study directory: {paths['root']}")


if __name__ == "__main__":
    main()
