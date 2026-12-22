"""
Shared data loading functions for JAX-ENT example scripts.

Consolidates the 5+ near-identical ``load_all_optimization_results`` variants,
``load_clustering_results``, ``load_features_and_topology``, and other loading
helpers scattered across example scripts.
"""

from __future__ import annotations

import glob
import functools
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import jax.numpy as jnp
import MDAnalysis as mda
from jax import Array

import jaxent.src.interfaces.topology as pt
from jaxent.src.custom_types.config import FeaturiserSettings
from jaxent.src.analysis.frame_weights import validated_frame_weight_simplex
from jaxent.src.data.splitting.split import DataSplitter
from jaxent.src.featurise import run_featurise
from jaxent.src.interfaces.builder import Experiment_Builder
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.forwardmodel import BV_model
from jaxent.src.utils.hdf import load_optimization_history_from_file
from jaxent.examples.common.legacy_thresholds import recover_convergence_thresholds_from_sidecar


# ---------------------------------------------------------------------------
# Filename parsing helpers
# ---------------------------------------------------------------------------


def load_hdx_timepoints_minutes(
    path: str | Path,
    *,
    drop_initial_zero: bool = True,
) -> np.ndarray:
    """Load an HDX protocol time file expressed in hours and return minutes.

    The MoPrP ``moprp.times`` source includes an initial zero-time reference
    that has no corresponding uptake column.  Production fitting therefore
    drops that value and uses the remaining exact protocol times.
    """
    source = Path(path)
    timepoints_hours = np.asarray(np.loadtxt(source, dtype=float), dtype=float).reshape(-1)
    if drop_initial_zero:
        if timepoints_hours.size == 0 or not np.isclose(timepoints_hours[0], 0.0):
            raise ValueError(f"Expected an initial zero timepoint in {source}")
        timepoints_hours = timepoints_hours[1:]
    timepoints_minutes = timepoints_hours * 60.0
    if (
        timepoints_minutes.size == 0
        or not np.isfinite(timepoints_minutes).all()
        or np.any(timepoints_minutes <= 0)
        or np.any(np.diff(timepoints_minutes) <= 0)
    ):
        raise ValueError(f"Invalid HDX timepoint grid in {source}")
    return timepoints_minutes


def validate_hdx_timepoint_count(
    datapoints: list,
    timepoints: np.ndarray,
    *,
    label: str,
) -> None:
    """Require every HDX uptake vector to match the protocol time grid."""
    expected = int(np.asarray(timepoints).size)
    mismatches = [
        (index, int(np.asarray(datapoint.extract_features()).size))
        for index, datapoint in enumerate(datapoints)
        if int(np.asarray(datapoint.extract_features()).size) != expected
    ]
    if mismatches:
        preview = ", ".join(f"{index}:{size}" for index, size in mismatches[:5])
        raise ValueError(
            f"{label} HDX vectors do not match the {expected}-point protocol "
            f"(index:length {preview})"
        )


def extract_maxent_value_from_filename(filename: str) -> float | None:
    """Extract the maxent value from a result filename.

    The convention is ``..._maxent<value>_...`` where *value* is a float.
    Returns ``None`` if no match is found.
    """
    match = re.search(r"_maxent(\d+(?:\.\d+)?)", filename)
    if match:
        return float(match.group(1))
    return None


# ---------------------------------------------------------------------------
# Optimisation result loading
# ---------------------------------------------------------------------------


def load_all_optimization_results(
    results_dir: str,
    split_type: str | None = None,
    ensembles: List[str] | None = None,
    loss_functions: List[str] | None = None,
    num_splits: int = 3,
    EMA: bool = False,
    maxent_values: List[float] | None = None,
) -> Dict:
    """Load optimisation results from HDF5 files for a single split type.

    Returns ``{ensemble: {loss_name: {split_idx: {maxent_val: history}}}}``.
    """
    if ensembles is None:
        ensembles = []
    if loss_functions is None:
        loss_functions = []

    results: Dict = {}
    load_dir = os.path.join(results_dir, split_type) if split_type else results_dir
    if not os.path.exists(load_dir):
        print(f"Directory not found: {load_dir}")
        return results

    hdf_suffix = "results_EMA.hdf5" if EMA else "results.hdf5"

    for ensemble in ensembles:
        results[ensemble] = {}
        for loss_name in loss_functions:
            results[ensemble][loss_name] = {}
            for split_idx in range(num_splits):
                if split_type:
                    pattern = f"{ensemble}_{loss_name}_{split_type}_split{split_idx:03d}_maxent*_{hdf_suffix}"
                else:
                    pattern = f"{ensemble}_{loss_name}_split{split_idx:03d}_maxent*_{hdf_suffix}"

                matching_files = glob.glob(os.path.join(load_dir, pattern))
                if matching_files:
                    results[ensemble][loss_name][split_idx] = {}
                    for filepath in matching_files:
                        filename = os.path.basename(filepath)
                        maxent_val = extract_maxent_value_from_filename(filename)
                        if maxent_val is not None:
                            try:
                                history = load_optimization_history_from_file(
                                    filepath,
                                    legacy_convergence_recovery=functools.partial(
                                        recover_convergence_thresholds_from_sidecar, filepath
                                    ),
                                )
                                results[ensemble][loss_name][split_idx][maxent_val] = history
                                print(f"Loaded: {filename}")
                            except Exception as e:
                                print(f"Failed to load {filename}: {e}")
                else:
                    results[ensemble][loss_name][split_idx] = None
    return results


def load_all_optimization_results_with_maxent(
    results_dir: str,
    ensembles: List[str],
    loss_functions: List[str],
    num_splits: int,
    EMA: bool = False,
) -> Dict:
    """Load results including maxent values, auto-discovering split types.

    Returns ``{split_type: {ensemble: {loss_name: {maxent_val: {split_idx: history}}}}}``
    """
    results: Dict = {}
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return results

    split_types = [
        d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))
    ]
    if not split_types:
        split_types = ["_flat"]

    hdf_pattern = "results_EMA.hdf5" if EMA else "results.hdf5"

    for split_type in split_types:
        results[split_type] = {}
        split_type_dir = results_dir if split_type == "_flat" else os.path.join(results_dir, split_type)

        if not os.path.exists(split_type_dir):
            continue

        for ensemble in ensembles:
            results[split_type][ensemble] = {}
            for loss_name in loss_functions:
                results[split_type][ensemble][loss_name] = {}

                prefix = f"{ensemble}_{loss_name}_split" if split_type == "_flat" else f"{ensemble}_{loss_name}_{split_type}_split"
                files = [
                    f for f in os.listdir(split_type_dir)
                    if f.startswith(prefix) and f.endswith(hdf_pattern)
                ]

                for filename in files:
                    match = re.search(r"split(\d{3})_maxent(\d+(?:\.\d+)?)", filename)
                    if match:
                        split_idx = int(match.group(1))
                        maxent_val = float(match.group(2))
                    else:
                        match = re.search(r"split(\d{3})", filename)
                        if match:
                            split_idx = int(match.group(1))
                            maxent_val = 0.0
                        else:
                            continue

                    if maxent_val not in results[split_type][ensemble][loss_name]:
                        results[split_type][ensemble][loss_name][maxent_val] = {}

                    filepath = os.path.join(split_type_dir, filename)
                    try:
                        history = load_optimization_history_from_file(
                            filepath,
                            legacy_convergence_recovery=functools.partial(
                                recover_convergence_thresholds_from_sidecar, filepath
                            ),
                        )
                        results[split_type][ensemble][loss_name][maxent_val][split_idx] = history
                        print(f"Loaded: {filepath}")
                    except Exception as e:
                        print(f"Failed to load {filepath}: {e}")
                        results[split_type][ensemble][loss_name][maxent_val][split_idx] = None

    # Clean up empty _flat placeholder
    if "_flat" in results and not any(results["_flat"].values()):
        del results["_flat"]
    return results


def load_all_optimization_results_2d(
    results_dir: str,
    ensembles: List[str],
    loss_functions: List[str],
    bv_reg_functions: List[str],
    num_splits: int = 3,
    EMA: bool = False,
    verbose: bool = True,
) -> Dict:
    """Load results for 2D hyperparameter sweeps (maxent + bv_reg).

    Returns ``{split_type: {ensemble: {loss_fn: {bv_reg_fn: {maxent: {bv_reg: {split_idx: history}}}}}}}``.
    """
    results: Dict = {}
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return results

    split_types = [
        d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))
    ]

    hdf_pattern = "results_EMA.hdf5" if EMA else "results.hdf5"

    for split_type in split_types:
        results[split_type] = {}
        split_type_dir = os.path.join(results_dir, split_type)

        for ensemble in ensembles:
            results[split_type][ensemble] = {}
            for loss_name in loss_functions:
                results[split_type][ensemble][loss_name] = {}
                for bv_reg_fn in bv_reg_functions:
                    results[split_type][ensemble][loss_name][bv_reg_fn] = {}

                    files = [
                        f
                        for f in os.listdir(split_type_dir)
                        if f.startswith(f"{ensemble}_{loss_name}_{split_type}_split")
                        and f"bvregfn{bv_reg_fn}" in f
                        and f.endswith(hdf_pattern)
                    ]

                    for filename in files:
                        match = re.search(
                            r"split(\d{3})_maxent([\d.]+)_bvreg([\d.]+)_bvregfn([A-Za-z0-9]+)",
                            filename,
                        )
                        if match:
                            split_idx = int(match.group(1))
                            maxent_val = float(match.group(2))
                            bvreg_val = float(match.group(3))
                            
                            filepath = os.path.join(split_type_dir, filename)
                            config_path = filepath.replace("_results.hdf5", "_config.json")
                            if os.path.exists(config_path):
                                try:
                                    with open(config_path) as config_file:
                                        config_data = json.load(config_file)
                                    configured_bv = config_data.get("loss_config", {}).get("bv_reg_scaling")
                                    if configured_bv is not None:
                                        bvreg_val = float(configured_bv)
                                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                                    pass
                            if maxent_val not in results[split_type][ensemble][loss_name][bv_reg_fn]:
                                results[split_type][ensemble][loss_name][bv_reg_fn][maxent_val] = {}
                            if bvreg_val not in results[split_type][ensemble][loss_name][bv_reg_fn][maxent_val]:
                                results[split_type][ensemble][loss_name][bv_reg_fn][maxent_val][bvreg_val] = {}
                            try:
                                history = load_optimization_history_from_file(
                                    filepath,
                                    legacy_convergence_recovery=functools.partial(
                                        recover_convergence_thresholds_from_sidecar, filepath
                                    ),
                                )
                                results[split_type][ensemble][loss_name][bv_reg_fn][maxent_val][bvreg_val][split_idx] = history
                            except Exception as e:
                                print(f"Failed to load {filename}: {e}")
                                results[split_type][ensemble][loss_name][bv_reg_fn][maxent_val][bvreg_val][split_idx] = None
    return results


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def load_clustering_results(
    clustering_dir: str,
    ensemble_clustering_map: Dict[str, str] | None = None,
) -> Dict:
    """Load clustering results from nested subdirectories.

    Parameters
    ----------
    clustering_dir:
        Base directory containing per-ensemble clustering subdirectories.
    ensemble_clustering_map:
        ``{ensemble_name: subdirectory_name}`` mapping.  When ``None``, the
        subdirectory is discovered automatically.

    Returns
    -------
    ``{ensemble_name: {"cluster_assignments": ndarray, "frame_data": DataFrame}}``
    """
    if not os.path.exists(clustering_dir):
        print(f"Clustering directory not found: {clustering_dir}")
        return {}

    clustering_results: Dict = {}

    # Detect Exp1 flat-CSV format: cluster_assignments_<ensemble>.csv files directly
    # in clustering_dir (as opposed to the nested subdirectory format used by Exp2/3).
    flat_csv_files = glob.glob(os.path.join(clustering_dir, "cluster_assignments_*.csv"))
    if flat_csv_files:
        for csv_path in sorted(flat_csv_files):
            filename = os.path.basename(csv_path)
            ensemble_name = filename.replace("cluster_assignments_", "").replace(".csv", "")
            cluster_df = pd.read_csv(csv_path)
            # Normalise column name: flat format uses "cluster_assignment" (singular),
            # whereas the nested format uses "cluster_label".
            if "cluster_assignment" in cluster_df.columns and "cluster_label" not in cluster_df.columns:
                cluster_df = cluster_df.rename(columns={"cluster_assignment": "cluster_label"})
            clustering_results[ensemble_name] = {
                "cluster_assignments": cluster_df["cluster_label"].values,
                "frame_data": cluster_df,
            }
            print(
                f"Loaded cluster assignments (flat format) for {ensemble_name}: "
                f"{len(cluster_df)} frames"
            )
        return clustering_results

    if ensemble_clustering_map is None:
        # Auto-discover: each subdirectory that contains a *_frame_to_cluster.csv
        for subdir in os.listdir(clustering_dir):
            subdir_path = os.path.join(clustering_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            csv_files = glob.glob(os.path.join(subdir_path, "*_frame_to_cluster.csv"))
            for csv_path in csv_files:
                cluster_df = pd.read_csv(csv_path)
                clustering_results[subdir] = {
                    "cluster_assignments": cluster_df["cluster_label"].values,
                    "frame_data": cluster_df,
                }
                print(f"Loaded cluster assignments for {subdir}: {len(cluster_df)} frames")
    else:
        for ensemble_name, subdir in ensemble_clustering_map.items():
            csv_path = os.path.join(clustering_dir, subdir, f"{subdir}_frame_to_cluster.csv")
            if os.path.exists(csv_path):
                cluster_df = pd.read_csv(csv_path)
                clustering_results[ensemble_name] = {
                    "cluster_assignments": cluster_df["cluster_label"].values,
                    "frame_data": cluster_df,
                }
                print(f"Loaded cluster assignments for {ensemble_name}: {len(cluster_df)} frames")
            else:
                print(f"Warning: Clustering file not found for {ensemble_name} at {csv_path}")

    return clustering_results


def load_clustering_for_ensemble(
    ensemble_name: str,
    clustering_base_dir: str,
    ensemble_clustering_map: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load clustering results for a single ensemble.

    Returns a DataFrame with a ``cluster_label`` column.
    """
    if ensemble_clustering_map is None:
        subdir = ensemble_name
    else:
        if ensemble_name not in ensemble_clustering_map:
            raise ValueError(
                f"Unknown ensemble: {ensemble_name}. Expected one of {list(ensemble_clustering_map.keys())}"
            )
        subdir = ensemble_clustering_map[ensemble_name]

    csv_path = os.path.join(clustering_base_dir, subdir, f"{subdir}_frame_to_cluster.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Clustering file not found: {csv_path}")

    cluster_df = pd.read_csv(csv_path)
    if "cluster_label" not in cluster_df.columns:
        raise ValueError(f"Expected 'cluster_label' column in {csv_path}")
    print(f"Loaded {len(cluster_df)} frames with {cluster_df['cluster_label'].nunique()} clusters for {ensemble_name}")
    return cluster_df


# ---------------------------------------------------------------------------
# Experimental data loading
# ---------------------------------------------------------------------------


def load_experimental_data(
    results_dir: str,
    datasplit_dir: str,
    split_type: str,
    split_idx: int,
) -> Tuple:
    """Load train/val/test experimental data for one split.

    Returns ``(train_data, val_data, test_data, timepoints_array)``.
    """
    from jaxent.src.custom_types.HDX import HDX_peptide

    split_path = os.path.join(datasplit_dir, split_type, f"split_{split_idx:03d}")

    train_csv_path = os.path.join(split_path, "train_dfrac.csv")
    train_data = HDX_peptide.load_list_from_files(
        json_path=os.path.join(split_path, "train_topology.json"),
        csv_path=train_csv_path,
    )

    df_train = pd.read_csv(train_csv_path)
    required_cols = {"datapoint_type", "feature_length"}
    timepoints = [float(col) for col in df_train.columns if col not in required_cols]

    val_data = HDX_peptide.load_list_from_files(
        json_path=os.path.join(split_path, "val_topology.json"),
        csv_path=os.path.join(split_path, "val_dfrac.csv"),
    )
    test_data = HDX_peptide.load_list_from_files(
        json_path=os.path.join(datasplit_dir, "full_dataset_topology.json"),
        csv_path=os.path.join(datasplit_dir, "full_dataset_dfrac.csv"),
    )

    return train_data, val_data, test_data, np.array(timepoints)


# ---------------------------------------------------------------------------
# Features & topology
# ---------------------------------------------------------------------------


def load_features_and_topology(
    features_dir: str,
    ensemble_name: str,
    ensemble_feature_map: Dict[str, str] | None = None,
):
    """Load BV features and topology for an ensemble.

    Returns ``(features: BV_input_features, topology: list[Partial_Topology])``.
    """
    from jaxent.src.models.HDX.BV.features import BV_input_features
    import jaxent.src.interfaces.topology as pt

    feature_name = (ensemble_feature_map or {}).get(ensemble_name, ensemble_name)
    feature_path = os.path.join(features_dir, f"features_{feature_name}.npz")
    topology_path = feature_path.replace("features_", "topology_").replace(".npz", ".json")

    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    if not os.path.exists(topology_path):
        raise FileNotFoundError(f"Topology file not found: {topology_path}")

    features = BV_input_features.load(feature_path)
    feature_top = pt.PTSerialiser.load_list_from_json(topology_path)

    return features, feature_top


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------


def augment_best_models_with_metrics(
    best_models_df: pd.DataFrame,
    results: Dict,
    clustering_data: Dict[str, pd.DataFrame],
    target_ratios: Dict[str, float],
    state_mapping: Dict[int, str],
) -> pd.DataFrame:
    """Augment best-models DataFrame with KL divergence and JSD recovery metrics."""
    from .analysis import kl_divergence, calculate_recovery_JSD

    augmented_rows: list[dict] = []

    for _, row in best_models_df.iterrows():
        ensemble = row["ensemble"]
        loss_func = row["loss_function"]
        split_idx = int(row["split"])
        maxent_val = row["maxent_value"]
        conv_threshold = float(row["convergence_threshold"])
        # Navigate nested dict
        history = None
        entry = results.get(ensemble, {}).get(loss_func, {}).get(split_idx, None)
        if entry is None:
            continue
        if isinstance(entry, dict):
            history = entry.get(maxent_val) or entry.get(str(maxent_val))
        else:
            history = entry

        if history is None or not getattr(history, "convergence_states", None):
            continue
        from .analysis.convergence_labels import find_state_nearest_threshold
        _, state = find_state_nearest_threshold(history, conv_threshold)
        if state is None:
            continue
        if not (hasattr(state, "params") and hasattr(state.params, "frame_weight_simplex") and state.params.frame_weight_simplex is not None):
            continue

        weights = validated_frame_weight_simplex(state.params.frame_weight_simplex)
        uniform_prior = np.ones(len(weights)) / len(weights)
        kl_div = kl_divergence(weights, uniform_prior)

        js_div = np.nan
        recovery_percent = np.nan

        if ensemble in clustering_data:
            cluster_df = clustering_data[ensemble]
            cluster_assignments = cluster_df["cluster_label"] if isinstance(cluster_df, pd.DataFrame) else cluster_df
            if len(weights) == len(cluster_assignments):
                normalized_weights = weights / np.sum(weights)
                js_div_val, _ = calculate_recovery_JSD(
                    cluster_assignments, normalized_weights, target_ratios, state_mapping
                )
                if not np.isnan(js_div_val):
                    js_div = js_div_val
                    recovery_percent = (1.0 - np.sqrt(js_div_val)) * 100.0

        row_dict = row.to_dict()
        row_dict.update(
            {
                "kl_divergence": kl_div,
                "js_divergence": float(js_div) if not np.isnan(js_div) else 0.0,
                "js_distance": float(np.sqrt(js_div)) if not np.isnan(js_div) else 0.0,
                "recovery_percent": float(recovery_percent) if not np.isnan(recovery_percent) else 0.0,
            }
        )
        augmented_rows.append(row_dict)

    return pd.DataFrame(augmented_rows)


# ---------------------------------------------------------------------------
# Data splitting (Saving)
# ---------------------------------------------------------------------------


def save_split_data(
    output_dir: str,
    split_type: str,
    split_idx: int,
    train_data: List[Any],
    val_data: List[Any],
    test_data: List[Any],
):
    """Save train/val/test data splits to CSV and JSON (topology)."""
    split_path = os.path.join(output_dir, split_type, f"split_{split_idx:03d}")
    os.makedirs(split_path, exist_ok=True)

    from jaxent.src.custom_types.HDX import HDX_peptide

    # Save training data
    HDX_peptide.save_list_to_files(
        data_list=train_data,
        json_path=os.path.join(split_path, "train_topology.json"),
        csv_path=os.path.join(split_path, "train_dfrac.csv"),
    )

    # Save validation data
    HDX_peptide.save_list_to_files(
        data_list=val_data,
        json_path=os.path.join(split_path, "val_topology.json"),
        csv_path=os.path.join(split_path, "val_dfrac.csv"),
    )

    # Note: Test data is usually saved once as full_dataset at the root
    # but we can save it per split if requested by experiment structure.
    HDX_peptide.save_list_to_files(
        data_list=test_data,
        json_path=os.path.join(output_dir, "full_dataset_topology.json"),
        csv_path=os.path.join(output_dir, "full_dataset_dfrac.csv"),
    )
    print(f"Saved split {split_idx} to {split_path}")


# ---------------------------------------------------------------------------
# Processed run scanning
# ---------------------------------------------------------------------------


def load_processed_run_info(
    processed_data_dir: str,
    ensemble_pattern: str,
    extra_group_names: List[str] | None = None,
) -> Tuple[List[Dict], List[Tuple]]:
    """Scan processed output directories and extract run metadata.

    Parameters
    ----------
    processed_data_dir:
        Directory containing per-split-type subdirectories, each with
        processed run sub-directories named by run ID.
    ensemble_pattern:
        Compiled-ready regex string with **at least 5 capture groups** in order:
        ``(ensemble, loss_name, split_type, split_idx, maxent_value, ...)``.

        Example (Exp1/Exp2)::

            r"(ISO_BI|ISO_TRI)_(mcMSE|MSE|Sigma_MSE)_(.+?)_split(\\d+)_maxent([\\d.]+)"

        Example (Exp3 with extra groups)::

            r"(AF2_MSAss|AF2_filtered)_..._maxent([\\d.]+)_bvreg([\\d.]+)_bvregfn([A-Za-z0-9]+)"

    extra_group_names:
        Optional list of names for capture groups beyond the fixed 5.  When
        provided, the extra captured values are added to each ``run_info`` dict
        under the given names.  ``None`` (default) means no extra groups.

    Returns
    -------
    all_run_info:
        List of dicts, one per matched run directory.  Keys: ``run_id``,
        ``full_run_path``, ``ensemble``, ``loss_name``, ``run_split_type``,
        ``split_idx_str``, ``split_idx``, ``maxent_value``,
        ``actual_split_type``, plus any keys from *extra_group_names*.
    unique_configs:
        Sorted list of ``(ensemble, run_split_type, split_idx_str)`` tuples
        representing distinct data-loading configurations.
    """
    all_run_info: List[Dict] = []
    if not os.path.exists(processed_data_dir):
        print(f"Processed data directory not found: {processed_data_dir}")
        return all_run_info, []

    compiled = re.compile(ensemble_pattern)

    for split_type_dir in os.listdir(processed_data_dir):
        full_split_type_path = os.path.join(processed_data_dir, split_type_dir)
        if not os.path.isdir(full_split_type_path):
            continue

        actual_split_type = split_type_dir if split_type_dir != "_flat" else "flat"

        for run_id in os.listdir(full_split_type_path):
            full_run_path = os.path.join(full_split_type_path, run_id)
            if not os.path.isdir(full_run_path):
                continue

            match = compiled.match(run_id)
            if not match:
                continue

            groups = match.groups()
            ensemble, loss_name, run_split_type, split_idx_str, maxent_str = groups[:5]

            run_info: Dict = {
                "run_id": run_id,
                "full_run_path": full_run_path,
                "ensemble": ensemble,
                "loss_name": loss_name,
                "run_split_type": run_split_type,
                "split_idx_str": split_idx_str,
                "split_idx": int(split_idx_str),
                "maxent_value": float(maxent_str),
                "actual_split_type": actual_split_type,
            }
            if extra_group_names:
                for name, value in zip(extra_group_names, groups[5:]):
                    run_info[name] = value
            all_run_info.append(run_info)

    unique_configs = sorted(
        set((r["ensemble"], r["run_split_type"], r["split_idx_str"]) for r in all_run_info)
    )
    return all_run_info, unique_configs


# ---------------------------------------------------------------------------
# Split data loading
# ---------------------------------------------------------------------------


def load_split_data(
    split_dir: str,
) -> Tuple[List, np.ndarray, List, np.ndarray]:
    """Load train and validation data from a split directory.

    Parameters
    ----------
    split_dir:
        Path to a split directory containing ``train_topology.json``,
        ``train_dfrac.csv``, ``val_topology.json``, and ``val_dfrac.csv``.

    Returns
    -------
    ``(train_top, train_dfrac, val_top, val_dfrac)`` where ``*_top`` are lists
    of ``Partial_Topology`` objects and ``*_dfrac`` are ``np.ndarray`` of
    shape ``(n_peptides, n_timepoints)``.
    """
    from jaxent.src.custom_types.datapoint import ExpD_Datapoint
    from jaxent.src.custom_types.HDX import HDX_peptide

    train_datapoints = ExpD_Datapoint.load_list_from_files(
        json_path=os.path.join(split_dir, "train_topology.json"),
        csv_path=os.path.join(split_dir, "train_dfrac.csv"),
        datapoint_class=HDX_peptide,
    )
    val_datapoints = ExpD_Datapoint.load_list_from_files(
        json_path=os.path.join(split_dir, "val_topology.json"),
        csv_path=os.path.join(split_dir, "val_dfrac.csv"),
        datapoint_class=HDX_peptide,
    )

    train_top = [dp.top for dp in train_datapoints]
    train_dfrac = np.array([dp.dfrac for dp in train_datapoints])
    val_top = [dp.top for dp in val_datapoints]
    val_dfrac = np.array([dp.dfrac for dp in val_datapoints])

    return train_top, train_dfrac, val_top, val_dfrac


# ---------------------------------------------------------------------------
# Featurisation helpers
# ---------------------------------------------------------------------------


def load_sequence_residue_names(seq_path: str, first_resid: int = 1) -> dict[int, str]:
    """Map residue ids to one-letter codes from a plain sequence file.

    Whitespace is ignored; the first letter is ``first_resid``.  Used as the
    ``residue_names`` proline lookup for sparse-map row normalisation.
    """
    with open(seq_path) as handle:
        sequence = "".join(handle.read().split())
    return {first_resid + offset: letter.upper() for offset, letter in enumerate(sequence)}


def load_HDXer_kints(kint_path: str) -> tuple[Array, list[pt.Partial_Topology]]:
    """Load intrinsic rates from a 2-column .dat file.

    Parses lines of the form ``<resid> <rate>`` (whitespace-separated),
    ignoring blank lines and ``#``-prefixed comments.

    Returns
    -------
    (kints, topology_list)
        ``kints`` is a ``jnp.array`` of exchange rates; ``topology_list`` is a
        list of single-residue ``Partial_Topology`` objects (chain ``'A'``).
    """
    rates = []
    topology_list = []
    with open(kint_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            resid, rate = int(parts[0]), float(parts[1])
            rates.append(rate)
            # Assuming chain 'A' as a default for intrinsic rates if not specified in the file
            topology_list.append(pt.TopologyFactory.from_single(chain="A", residue=resid))
    kints = jnp.array(rates)
    return kints, topology_list


def align_kints_to_feature_topology(
    kint_data: tuple[Array, list[pt.Partial_Topology]],
    feature_topology: list[pt.Partial_Topology],
) -> Array:
    """Align a residue-rate provider exactly to a featurised topology.

    Extra provider residues are permitted because non-exchanging N termini and
    prolines may be present in source rate files.  Duplicate provider keys,
    missing feature keys, multi-residue entries, and nonpositive active rates
    are rejected rather than positionally padded or truncated.
    """

    rates, rate_topology = kint_data
    rates_array = np.asarray(rates, dtype=float)
    if rates_array.ndim != 1 or len(rates_array) != len(rate_topology):
        raise ValueError("intrinsic rates and rate topology must be aligned vectors")

    rate_by_key: dict[tuple[str, int], float] = {}
    for rate, topology in zip(rates_array, rate_topology):
        residues = topology._get_active_residues(check_trim=False)
        if len(residues) != 1:
            raise ValueError("intrinsic-rate topology entries must each contain one residue")
        key = (str(topology.chain), int(residues[0]))
        if key in rate_by_key:
            raise ValueError(f"duplicate intrinsic rate for topology key {key}")
        rate_by_key[key] = float(rate)

    aligned = []
    missing = []
    for topology in feature_topology:
        residues = topology._get_active_residues(check_trim=False)
        if len(residues) != 1:
            raise ValueError("feature topology entries must each contain one residue")
        key = (str(topology.chain), int(residues[0]))
        if key not in rate_by_key:
            missing.append(key)
        else:
            aligned.append(rate_by_key[key])

    if missing:
        raise ValueError(f"intrinsic-rate provider is missing feature residues: {missing}")
    aligned_array = np.asarray(aligned, dtype=float)
    if np.any(~np.isfinite(aligned_array)) or np.any(aligned_array <= 0):
        bad = [
            (str(topology.chain), int(topology._get_active_residues(check_trim=False)[0]))
            for topology, rate in zip(feature_topology, aligned_array)
            if not np.isfinite(rate) or rate <= 0
        ]
        raise ValueError(f"feature residues require finite positive intrinsic rates: {bad}")
    return jnp.asarray(aligned_array)


def featurise_trajectory(
    trajectory_path: str,
    topology_path: str,
    output_dir: str,
    output_name: str,
    bv_config,
    featuriser_settings: FeaturiserSettings,
    kint_data: tuple[Array, list[pt.Partial_Topology]],
) -> tuple[str, str]:
    """Featurise a single trajectory and save the results.

    Parameters
    ----------
    trajectory_path:
        Path to the MD trajectory file.
    topology_path:
        Path to the topology/reference PDB file.
    output_dir:
        Directory to save output ``.npz`` and ``.json`` files.
    output_name:
        Base name for output files (e.g. ``'iso_tri'``, ``'AF2_MSAss'``).
    bv_config:
        ``BV_model_Config`` instance.
    featuriser_settings:
        ``FeaturiserSettings`` instance.
    kint_data:
        ``(kints_array, kint_topology_list)`` as returned by
        :func:`load_HDXer_kints`.

    Returns
    -------
    (features_path, topology_save_path)
    """
    print(f"Featurising trajectory: {trajectory_path}")

    universe = mda.Universe(topology_path, trajectory_path)

    ensemble = Experiment_Builder(
        universes=[universe],
        forward_models=[BV_model(bv_config)],
    )

    features, feature_topology = run_featurise(
        ensemble=ensemble,
        config=featuriser_settings,
    )

    # Extract first element (single universe/model)
    features, feature_topology = features[0], feature_topology[0]

    print(f"Featurised trajectory: {trajectory_path}")
    print(f"Heavy contacts length: {len(features.heavy_contacts)}")
    print(f"Acceptor contacts length: {len(features.acceptor_contacts)}")
    print(f"Kints length: {len(features.k_ints)}")

    aligned_kints = align_kints_to_feature_topology(kint_data, feature_topology)

    features = BV_input_features(
        heavy_contacts=features.heavy_contacts,
        acceptor_contacts=features.acceptor_contacts,
        k_ints=aligned_kints,
    )

    features_path = os.path.join(output_dir, f"features_{output_name}.npz")
    features.save(features_path)
    print(f"Saved {output_name} features to: {features_path}")

    topology_save_path = os.path.join(output_dir, f"topology_{output_name}.json")
    pt.PTSerialiser.save_list_to_json(feature_topology, topology_save_path)
    print(f"Saved {output_name} topology to: {topology_save_path}")

    return features_path, topology_save_path


# ---------------------------------------------------------------------------
# Data splitting runner
# ---------------------------------------------------------------------------


def run_data_splits(
    num_splits: int,
    output_dir: str,
    hdx_data: List,
    feature_topology: List[pt.Partial_Topology],
    split_type: str = "random",
    remove_overlap: bool = True,
    universe=None,
    *,
    peptide_trim: int = 1,
    min_split_size: int | None = None,
    n_clusters: int = 25,
    plot: bool = False,
    peptide_plot: bool = False,
    groups=None,
    peptide_disjoint: bool = False,
    strata: str = "alternating",
) -> None:
    """Run multiple data splits and save each to its own folder.

    Parameters
    ----------
    num_splits:
        Number of different splits to generate.
    output_dir:
        Base directory to save all splits (sub-directories created automatically).
    hdx_data:
        List of ``HDX_peptide`` objects.
    feature_topology:
        List of ``Partial_Topology`` objects for features.
    split_type:
        One of ``"random"``, ``"sequence"``, ``"sequence_cluster"``,
        ``"sequence_cluster_stratified"``, ``"stratified"``, ``"spatial"``.
    remove_overlap:
        Whether to remove overlapping residues between train and val sets.
    universe:
        ``MDAnalysis.Universe`` required for ``"spatial"`` split type.
    peptide_trim:
        Passed to ``DataSplitter``.  Exp1 default ``1``; Exp2 uses ``2``.
    min_split_size:
        Passed to ``DataSplitter`` only when not ``None``.  Exp2 uses ``4``.
    n_clusters:
        Number of clusters for ``"sequence_cluster"`` split.  Exp1 default
        ``25``; Exp2 uses ``7``.
    plot:
        Whether to generate and save sequence distribution plots.
    peptide_plot:
        Passed to ``plot_split_visualization``.  Set ``True`` for peptide-based
        data, ``False`` for single-residue protection factors.
    groups:
        ``"sequence_cluster_stratified"`` only: optional callable mapping a datapoint to a group key;
        a group (e.g. the residues of one peptide segment) is assigned to train or val as a whole.
        ``n_clusters`` sets the number of sequence clusters.
    peptide_disjoint:
        ``"sequence_cluster_stratified"`` only: every datapoint in exactly one set (see
        ``DataSplitter.sequence_cluster_stratified_split``); requires ``remove_overlap=False``.
    strata:
        ``"sequence_cluster_stratified"`` only: ``"alternating"`` (default) or ``"pairs"`` (see
        ``DataSplitter.sequence_cluster_stratified_split``).
    """
    from jaxent.src.custom_types.datapoint import ExpD_Datapoint
    from jaxent.src.data.loader import ExpD_Dataloader

    os.makedirs(output_dir, exist_ok=True)

    for split_idx in range(num_splits):
        print(f"\n=== Running split {split_idx + 1}/{num_splits} for type {split_type} ===")

        split_dir = os.path.join(output_dir, f"split_{split_idx:03d}")
        os.makedirs(split_dir, exist_ok=True)

        hdx_dataloader = ExpD_Dataloader(data=hdx_data)
        splitter_kwargs: Dict = dict(
            train_size=0.5,
            dataset=hdx_dataloader,
            common_residues=set(feature_topology),
            peptide_trim=peptide_trim,
            centrality=False,
            check_trim=True,
            random_seed=42 * split_idx,
        )
        if min_split_size is not None:
            splitter_kwargs["min_split_size"] = min_split_size
        splitter = DataSplitter(**splitter_kwargs)

        if split_type == "random":
            train_data, val_data = splitter.random_split(remove_overlap=remove_overlap)
        elif split_type == "sequence":
            train_data, val_data = splitter.sequence_split(remove_overlap=remove_overlap)
        elif split_type == "sequence_cluster":
            train_data, val_data = splitter.sequence_cluster_split(
                remove_overlap=remove_overlap, n_clusters=n_clusters
            )
        elif split_type == "sequence_cluster_stratified":
            train_data, val_data = splitter.sequence_cluster_stratified_split(
                remove_overlap=remove_overlap, n_clusters=n_clusters, groups=groups,
                peptide_disjoint=peptide_disjoint, strata=strata,
            )
        elif split_type == "stratified":
            train_data, val_data = splitter.stratified_random_split(remove_overlap=remove_overlap)
        elif split_type == "spatial":
            if universe is None:
                raise ValueError("MDAnalysis Universe must be provided for spatial split.")
            train_data, val_data = splitter.spatial_split(
                universe=universe, remove_overlap=remove_overlap
            )
        else:
            raise ValueError(f"Unknown split type: {split_type}")

        print(f"Train data size: {len(train_data)}")
        print(f"Validation data size: {len(val_data)}")

        ExpD_Datapoint.save_list_to_files(
            train_data,
            json_path=os.path.join(split_dir, "train_topology.json"),
            csv_path=os.path.join(split_dir, "train_dfrac.csv"),
        )
        ExpD_Datapoint.save_list_to_files(
            val_data,
            json_path=os.path.join(split_dir, "val_topology.json"),
            csv_path=os.path.join(split_dir, "val_dfrac.csv"),
        )
        print(f"Split {split_idx + 1} saved to {split_dir}")

        if plot:
            print(f"Generating split visualization for split {split_idx + 1}...")
            from jaxent.src.analysis.plots.optimisation import plot_split_visualization
            import matplotlib.pyplot as plt

            fig = plot_split_visualization(
                train_data=train_data,
                val_data=val_data,
                exp_data=hdx_data,
                peptide=peptide_plot,
            )
            plot_path = os.path.join(split_dir, "split_visualization.png")
            fig.savefig(plot_path)
            plt.close(fig)
            print(f"Split visualization saved to {plot_path}")
