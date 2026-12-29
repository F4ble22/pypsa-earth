# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
from pathlib import Path

import pandas as pd
import pypsa
import solve_network as solve_network_module
import yaml

CAPACITY_COMPONENTS = {
    "Generator": ("generators", "p_nom", "p_nom_opt", "p_nom_extendable"),
    "StorageUnit": (
        "storage_units",
        "p_nom",
        "p_nom_opt",
        "p_nom_extendable",
    ),
    "Store": ("stores", "e_nom", "e_nom_opt", "e_nom_extendable"),
    "Line": ("lines", "s_nom", "s_nom_opt", "s_nom_extendable"),
    "Link": ("links", "p_nom", "p_nom_opt", "p_nom_extendable"),
}


def fix_optimal_capacities(network, solved_network):
    """Apply annual optimal capacities and disable further expansion."""
    for component, (
        plural,
        nominal,
        optimal,
        extendable,
    ) in CAPACITY_COMPONENTS.items():
        frame = getattr(network, plural)
        if frame.empty:
            continue
        solved_frame = getattr(solved_network, plural)
        missing = frame.index.difference(solved_frame.index)
        if not missing.empty:
            raise ValueError(
                f"{component} components missing from annual solution: {missing.tolist()}"
            )

        fallback = (
            solved_frame[nominal].reindex(frame.index)
            if nominal in solved_frame
            else frame[nominal]
        )
        if optimal in solved_frame:
            capacities = solved_frame[optimal].reindex(frame.index).fillna(fallback)
        else:
            capacities = fallback
        capacities = capacities.fillna(frame[nominal]).astype(float)

        frame[nominal] = capacities
        if extendable in frame:
            frame[extendable] = False
        for suffix in ("_min", "_max"):
            bound = nominal + suffix
            if bound in frame:
                frame[bound] = capacities

    return network


def copy_hourly_time_series(network, hourly_network):
    """Copy hourly dynamic panels while retaining static annual components."""
    network.set_snapshots(hourly_network.snapshots)
    for component in network.iterate_components():
        hourly_frame = getattr(hourly_network, component.list_name)
        hourly_panel = getattr(hourly_network, component.list_name + "_t")
        missing = component.df.index.difference(hourly_frame.index)
        if not missing.empty:
            missing_dynamic = set()
            for key, target_frame in component.pnl.items():
                if target_frame.empty:
                    continue
                required = target_frame.columns.intersection(missing)
                missing_dynamic.update(required.difference(hourly_panel[key].columns))
            if missing_dynamic:
                raise ValueError(
                    f"{component.name} components with dynamic profiles missing from hourly network: {sorted(missing_dynamic)}"
                )

        target_panel = getattr(network, component.list_name + "_t")
        for key, target_frame in list(component.pnl.items()):
            hourly_frame = hourly_panel[key]
            columns = (
                target_frame.columns
                if not target_frame.columns.empty
                else hourly_frame.columns
            )
            if hourly_frame.empty:
                values = pd.DataFrame(
                    index=hourly_network.snapshots,
                    columns=columns,
                    dtype=float,
                )
            else:
                values = hourly_frame.reindex(
                    index=hourly_network.snapshots,
                    columns=columns,
                )
            target_panel[key] = values

    network.snapshot_weightings = hourly_network.snapshot_weightings.copy()
    return network


def slice_snapshots(network, start, end, inclusive="left"):
    """Restrict a network and all dynamic panels to the requested period."""
    snapshots = network.snapshots
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if snapshots.tz is not None:
        if start.tzinfo is None:
            start = start.tz_localize(snapshots.tz)
        if end.tzinfo is None:
            end = end.tz_localize(snapshots.tz)

    masks = {
        "left": (snapshots >= start) & (snapshots < end),
        "right": (snapshots > start) & (snapshots <= end),
        "both": (snapshots >= start) & (snapshots <= end),
        "neither": (snapshots > start) & (snapshots < end),
    }
    if inclusive not in masks:
        raise ValueError(f"Unsupported inclusive value: {inclusive}")
    selected = snapshots[masks[inclusive]]
    if selected.empty:
        raise ValueError("The requested dispatch period contains no snapshots.")

    weightings = network.snapshot_weightings.reindex(selected)
    network.set_snapshots(selected)
    for component in network.iterate_components():
        panel = getattr(network, component.list_name + "_t")
        for key, frame in list(component.pnl.items()):
            panel[key] = frame.reindex(selected)
    network.snapshot_weightings = weightings
    return network


def scale_temporal_global_constraints(network, annual_hours, dispatch_hours):
    """Scale annual CO2 and gas limits to the dispatch duration."""
    if annual_hours <= 0:
        raise ValueError("Annual snapshot weightings must have a positive sum.")
    fraction = dispatch_hours / annual_hours
    constraints = network.global_constraints
    for name in ("CO2Limit", "GasLimit"):
        if name in constraints.index and "constant" in constraints.columns:
            constraints.at[name, "constant"] *= fraction
    return network


def prepare_dispatch_network(
    annual_prepared_path,
    hourly_network_path,
    annual_solved_path,
    start,
    end,
    inclusive="left",
):
    """Build an hourly dispatch network from annual and hourly networks."""
    network = pypsa.Network(str(annual_prepared_path))
    hourly_network = pypsa.Network(str(hourly_network_path))
    solved_network = pypsa.Network(str(annual_solved_path))

    network = copy_hourly_time_series(network, hourly_network)
    network = fix_optimal_capacities(network, solved_network)
    annual_hours = float(network.snapshot_weightings.objective.sum())
    network = slice_snapshots(network, start, end, inclusive)
    dispatch_hours = float(network.snapshot_weightings.objective.sum())
    network = scale_temporal_global_constraints(network, annual_hours, dispatch_hours)
    network.meta.update(
        {
            "ac_dispatch": {
                "start": str(start),
                "end": str(end),
                "inclusive": inclusive,
                "annual_hours": annual_hours,
                "dispatch_hours": dispatch_hours,
                "capacities_fixed": True,
                "annual_prepared": str(annual_prepared_path),
                "annual_solved": str(annual_solved_path),
                "hourly_network": str(hourly_network_path),
            }
        }
    )
    return network


def solve_dispatch_network(network, config, solver_log):
    """Solve a prepared dispatch network and require an optimal status."""
    network = solve_network_module.prepare_network(
        network,
        config["solving"]["options"],
        config=config,
    )
    network = solve_network_module.solve_network(
        network,
        config=config,
        solving=config["solving"],
        opts=["Co2L"],
        log_fn=str(solver_log),
    )
    status = getattr(network, "solve_status", None)
    condition = getattr(network, "solve_condition", None)
    if status != "ok" or condition != "optimal":
        raise RuntimeError(
            f"Dispatch solve failed with status={status!r}, condition={condition!r}."
        )
    network.meta["ac_dispatch"]["solve_status"] = status
    network.meta["ac_dispatch"]["solve_condition"] = condition
    return network


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare and optionally solve an hourly AC dispatch period."
    )
    parser.add_argument("--annual-prepared", required=True, type=Path)
    parser.add_argument("--hourly-network", required=True, type=Path)
    parser.add_argument("--annual-solved", required=True, type=Path)
    parser.add_argument("--configfile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepared-output", type=Path)
    parser.add_argument("--solver-log", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--inclusive", default="left")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main():
    """Prepare and optionally solve an hourly AC dispatch period."""
    args = parse_args()
    with args.configfile.open() as stream:
        config = yaml.safe_load(stream)

    network = prepare_dispatch_network(
        args.annual_prepared,
        args.hourly_network,
        args.annual_solved,
        args.start,
        args.end,
        args.inclusive,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.prepared_output:
        args.prepared_output.parent.mkdir(parents=True, exist_ok=True)
        network.export_to_netcdf(str(args.prepared_output))
    if not args.prepare_only:
        solver_log = args.solver_log or args.output.with_suffix(".solver.log")
        solver_log.parent.mkdir(parents=True, exist_ok=True)
        network = solve_dispatch_network(network, config, solver_log)
    network.export_to_netcdf(str(args.output))


if __name__ == "__main__":
    main()
