from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from src.data.gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT


def process_group4cosmx_lung(group, gene_to_idx, k=32):
    """
    Process a group of spots belonging to a single cell for CosMx Lung data.
    Args:
        group: The DataFrame containing spot data for a single cell.
        gene_to_idx: A mapping from gene names to their indices.
        k: The number of nearest neighbors to consider for each spot.
    Return:
        A tuple containing:
            - cell_data: A pandas Series with cell-level information.
            - spot_df: A DataFrame with spot-level information.
    """
    # Create multi-label hot array for the cell
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 3), dtype=np.int32)
    gene_groups = (group.groupby("gene", observed=False)[["Nuclear", "Membrane", "Cytoplasmic"]].sum() > 0).astype(int)
    valid_genes = gene_groups.index[gene_groups.index.isin(gene_to_idx)]
    indices = [gene_to_idx[gene] for gene in valid_genes]
    if indices:
        multi_label_hot[indices] = gene_groups.loc[valid_genes].values

    cell_data = pd.Series(
        {
            "cell_id": group["cell_index"].iloc[0],
            "multi_label": multi_label_hot.flatten().tolist(),
        }
    )

    # Process spot-level data
    coords = group[["x_global_px", "y_global_px"]].values
    num_spots = len(coords)

    if num_spots > 1:
        mean = coords.mean(axis=0)
        std = coords.std(axis=0)
        coords = (coords - mean) / (std + 1e-8)

    knn_indices = np.full((num_spots, k), fill_value=-1, dtype=np.int32)
    if num_spots > 1:
        kdtree = cKDTree(coords)
        num_neighbors_to_query = min(k + 1, num_spots)
        _, neighbor_indices = kdtree.query(coords, k=num_neighbors_to_query)
        if num_neighbors_to_query > 1:
            valid_neighbors = neighbor_indices[:, 1:]
            knn_indices[:, : valid_neighbors.shape[1]] = valid_neighbors

    spot_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "gene": group["gene"].values,
            "Nuclear": group["Nuclear"].values,
            "Membrane": group["Membrane"].values,
            "Cytoplasmic": group["Cytoplasmic"].values,
            "knn_indices": list(knn_indices),
        }
    )

    return cell_data, spot_df


def process_group4nih3t3(group, gene_to_idx, k=32):
    """
    Process a group of spots belonging to a single cell for NIH3T3 data.
    Returns two pandas Series: one for cell-level data and one DataFrame for spot-level data.
    """
    if group.empty:
        return None, None

    # Create multi-label hot array for the cell
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 4), dtype=np.int32)
    gene_groups = (
        group.groupby("gene", observed=False)[["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]].sum() > 0
    ).astype(int)
    valid_genes = gene_groups.index[gene_groups.index.isin(gene_to_idx)]
    indices = [gene_to_idx[gene] for gene in valid_genes]
    if indices:
        multi_label_hot[indices] = gene_groups.loc[valid_genes].values

    cell_data = pd.Series(
        {
            "cell_id": group["cell"].iloc[0],
            "multi_label": multi_label_hot.flatten().tolist(),
        }
    )

    # Process spot-level data
    coords = group[["x", "y"]].values
    num_spots = len(coords)

    if num_spots > 1:
        mean = coords.mean(axis=0)
        std = coords.std(axis=0)
        coords = (coords - mean) / (std + 1e-8)
    if not isinstance(k, float):
        knn_indices = np.full((num_spots, k), fill_value=-1, dtype=np.int32)
        if num_spots > 1:
            kdtree = cKDTree(coords)
            num_neighbors_to_query = min(k + 1, num_spots)
            _, neighbor_indices = kdtree.query(coords, k=num_neighbors_to_query)
            if num_neighbors_to_query > 1:
                valid_neighbors = neighbor_indices[:, 1:]
                knn_indices[:, : valid_neighbors.shape[1]] = valid_neighbors
    else:
        knn_indices = np.full((num_spots, 0), fill_value=-1, dtype=np.int32)
    spot_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "gene": group["gene"].values,
            "knn_indices": list(knn_indices),
        }
    )

    return cell_data, spot_df


def process_group4u2os(group, gene_to_idx, k=32):
    """
    Process a group of spots belonging to a single cell for U2OS data.
    Returns two pandas Series: one for cell-level data and one DataFrame for spot-level data.
    """
    if group.empty:
        return None, None

    # Create multi-label hot array for the cell
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 4), dtype=np.int32)
    gene_groups = (
        group.groupby("gene", observed=False)[["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]].sum() > 1
    ).astype(int)
    valid_genes = gene_groups.index[gene_groups.index.isin(gene_to_idx)]
    indices = [gene_to_idx[gene] for gene in valid_genes]
    if indices:
        multi_label_hot[indices] = gene_groups.loc[valid_genes].values

    cell_data = pd.Series(
        {
            "cell_id": group["cell"].iloc[0],
            "multi_label": multi_label_hot.flatten().tolist(),
        }
    )

    # Process spot-level data
    coords = group[["x", "y"]].values
    num_spots = len(coords)

    if num_spots > 1:
        mean = coords.mean(axis=0)
        std = coords.std(axis=0)
        coords = (coords - mean) / (std + 1e-8)

    knn_indices = np.full((num_spots, k), fill_value=-1, dtype=np.int32)
    if num_spots > 1:
        kdtree = cKDTree(coords)
        num_neighbors_to_query = min(k + 1, num_spots)
        _, neighbor_indices = kdtree.query(coords, k=num_neighbors_to_query)
        if num_neighbors_to_query > 1:
            valid_neighbors = neighbor_indices[:, 1:]
            knn_indices[:, : valid_neighbors.shape[1]] = valid_neighbors

    spot_df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "gene": group["gene"].values,
            "knn_indices": list(knn_indices),
        }
    )

    return cell_data, spot_df


def _run_preprocess(
    *,
    cfg,
    mode,
    group_col,
    gene_to_idx,
    process_fn,
    k,
    df_transform=None,
    cell_df_transform=None,
    save_spots_tqdm=False,
):
    df = pd.read_pickle(cfg.input_path)
    if df_transform is not None:
        df = df_transform(df)

    groups = list(df.groupby(group_col, observed=True))
    cell_rows, spot_dfs = [], []
    max_workers = int(cfg.num_workers) if "num_workers" in cfg else cpu_count()
    max_workers = min(max_workers, len(groups)) if len(groups) > 0 else 1
    func = partial(process_fn, gene_to_idx=gene_to_idx, k=k)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for cell_data, spot_df in tqdm(
            executor.map(func, (group for _, group in groups)),
            total=len(groups),
            desc=f"Processing cells {mode}",
        ):
            if cell_data is not None:
                cell_rows.append(cell_data)
                spot_dfs.append(spot_df)

    cell_df = pd.DataFrame(cell_rows)
    if cell_df_transform is not None:
        cell_df = cell_df_transform(cell_df)

    preprocess_dir = Path(cfg.output_path)
    preprocess_dir.mkdir(parents=True, exist_ok=True)
    cell_fname = Path(cfg.input_path).name.replace(".pkl", "_cells.parquet")
    output_path = preprocess_dir / cell_fname
    cell_df.to_parquet(output_path, index=False)
    print(f"Processed cell data saved to {output_path}")

    spot_iter = tqdm(spot_dfs, desc="Saving spot data") if save_spots_tqdm else spot_dfs
    for i, spot_df in enumerate(spot_iter):
        cell_id = cell_df.iloc[i]["cell_id"]
        spot_fname = Path(cfg.input_path).name.replace(".pkl", f"_spots_{cell_id}.parquet")
        spot_output_path = preprocess_dir / spot_fname
        spot_df.to_parquet(spot_output_path, index=False)
    print(f"Processed spot data saved for {len(spot_dfs)} cells. Files in {preprocess_dir}")


def main():
    """
    Main function to load data, process it, and save to parquet.
    """
    # Expected CLI config keys (via OmegaConf.from_cli()):
    #   input_path: path to input pickled dataframe
    #   metadata_path: path to pickled metadata containing ordered 'genes'
    #   k: number of neighbors for k-NN
    #   mode: one of "CosMx_Lung", "NIH3T3", "U2OS"
    # Optional:
    #   num_workers: number of worker processes (defaults to cpu_count())

    cfg = OmegaConf.from_cli()

    k = cfg.k
    mode = cfg.mode

    if mode == "Lung":
        _run_preprocess(
            cfg=cfg,
            mode=mode,
            group_col="cell_index",
            gene_to_idx=LUNG_GENE2INT,
            process_fn=process_group4cosmx_lung,
            k=k,
            df_transform=lambda df: df[df["cell_ID"] != 0],
            save_spots_tqdm=True,
        )
    elif mode == "NIH3T3":
        _run_preprocess(
            cfg=cfg,
            mode=mode,
            group_col="cell",
            gene_to_idx=NIH3T3_GENE2INT,
            process_fn=process_group4nih3t3,
            k=k,
            cell_df_transform=lambda df: df.dropna(),
        )
    elif mode == "U2OS":
        _run_preprocess(
            cfg=cfg,
            mode=mode,
            group_col="cell",
            gene_to_idx=U2OS_GENE2INT,
            process_fn=process_group4u2os,
            k=k,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    main()
