import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from tqdm.auto import tqdm


def process_group4cosmx_lung(group, gene_to_idx, k=32):
    """
    Process a group of spots belonging to a single cell for CosMx Lung data.
    Returns two pandas Series: one for cell-level data and one DataFrame for spot-level data.
    """
    # Create multi-label hot array for the cell
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 3), dtype=np.int32)
    gene_groups = group.groupby("gene", observed=False)[["Nuclear", "Membrane", "Cytoplasmic"]].sum()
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
    gene_groups = group.groupby("gene", observed=False)[["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]].sum()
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


def process_group4u2os(group, gene_to_idx, k=32):
    """
    Process a group of spots belonging to a single cell for U2OS data.
    Returns two pandas Series: one for cell-level data and one DataFrame for spot-level data.
    """
    if group.empty:
        return None, None

    # Create multi-label hot array for the cell
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 3), dtype=np.int32)
    gene_groups = group.groupby("gene", observed=False)[["Nuclear", "Membrane", "Cytoplasmic"]].sum()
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
            "knn_indices": list(knn_indices),
        }
    )

    return cell_data, spot_df


def main():
    """
    Main function to load data, process it, and save to parquet.
    """
    cfg = OmegaConf.from_cli()

    input_path = cfg.input_path
    metadata_path = cfg.metadata_path
    k = cfg.k
    mode = cfg.mode

    if mode == "CosMx_Lung":
        df = pd.read_pickle(input_path)
        df = df[df["cell_ID"] != 0]
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        genes_ordered = metadata["genes"]
        gene_to_idx = {gene: i for i, gene in enumerate(genes_ordered)}

        groups = list(df.groupby("cell_index", observed=True))
        cell_rows, spot_dfs = [], []
        max_workers = int(cfg.num_workers) if "num_workers" in cfg else cpu_count()
        if max_workers > len(groups):
            max_workers = len(groups)
        func = partial(process_group4cosmx_lung, gene_to_idx=gene_to_idx, k=k)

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

        # Save cell data under a 'preprocess' folder next to the input file
        preprocess_dir = Path(input_path).parent / "preprocess"
        preprocess_dir.mkdir(parents=True, exist_ok=True)
        cell_fname = Path(input_path).name.replace(".pkl", f"_k{k}_cells.parquet")
        output_path = preprocess_dir / cell_fname
        cell_df.to_parquet(output_path, index=False)
        print(f"Processed cell data saved to {output_path}")

        # Save spot data into the same preprocess folder
        for i, spot_df in enumerate(spot_dfs):
            cell_id = cell_df.iloc[i]["cell_id"]
            spot_fname = Path(input_path).name.replace(".pkl", f"_k{k}_spots_{cell_id}.parquet")
            spot_output_path = preprocess_dir / spot_fname
            spot_df.to_parquet(spot_output_path, index=False)
        print(f"Processed spot data saved for {len(spot_dfs)} cells. Files in {preprocess_dir}")

    elif mode == "NIH3T3":
        df = pd.read_pickle(input_path)
        df = df[df["none"] != 1.0]
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        genes_ordered = metadata["genes"]
        gene_to_idx = {gene: i for i, gene in enumerate(genes_ordered)}

        groups = list(df.groupby("cell", observed=True))
        cell_rows, spot_dfs = [], []
        max_workers = int(cfg.num_workers) if "num_workers" in cfg else cpu_count()
        if max_workers > len(groups):
            max_workers = len(groups)
        func = partial(process_group4nih3t3, gene_to_idx=gene_to_idx, k=k)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for cell_data, spot_df in tqdm(
                executor.map(func, (group for _, group in groups)),
                total=len(groups),
                desc=f"Processing cells {mode}",
            ):
                if cell_data is not None:
                    cell_rows.append(cell_data)
                    spot_dfs.append(spot_df)

        cell_df = pd.DataFrame(cell_rows).dropna()
        # Save cell data under a 'preprocess' folder next to the input file
        preprocess_dir = Path(input_path).parent / "preprocess"
        preprocess_dir.mkdir(parents=True, exist_ok=True)
        cell_fname = Path(input_path).name.replace(".pkl", f"_k{k}_cells.parquet")
        output_path = preprocess_dir / cell_fname
        cell_df.to_parquet(output_path, index=False)
        print(f"Processed cell data saved to {output_path}")

        # Save spot data into the same preprocess folder
        for i, spot_df in enumerate(spot_dfs):
            cell_id = cell_df.iloc[i]["cell_id"]
            spot_fname = Path(input_path).name.replace(".pkl", f"_k{k}_spots_{cell_id}.parquet")
            spot_output_path = preprocess_dir / spot_fname
            spot_df.to_parquet(spot_output_path, index=False)
        print(f"Processed spot data saved for {len(spot_dfs)} cells. Files in {preprocess_dir}")

    elif mode == "U2OS":
        df = pd.read_pickle(input_path)
        df = df[df["none"] != 1.0]
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        genes_ordered = metadata["genes"]
        gene_to_idx = {gene: i for i, gene in enumerate(genes_ordered)}

        groups = list(df.groupby("cell"))
        cell_rows, spot_dfs = [], []
        max_workers = int(cfg.num_workers) if "num_workers" in cfg else cpu_count()
        if max_workers > len(groups):
            max_workers = len(groups)
        func = partial(process_group4u2os, gene_to_idx=gene_to_idx, k=k)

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

        # Save cell data under a 'preprocess' folder next to the input file
        preprocess_dir = Path(input_path).parent / "preprocess"
        preprocess_dir.mkdir(parents=True, exist_ok=True)
        cell_fname = Path(input_path).name.replace(".pkl", f"_k{k}_cells.parquet")
        output_path = preprocess_dir / cell_fname
        cell_df.to_parquet(output_path, index=False)
        print(f"Processed cell data saved to {output_path}")

        # Save spot data into the same preprocess folder
        for i, spot_df in enumerate(spot_dfs):
            cell_id = cell_df.iloc[i]["cell_id"]
            spot_fname = Path(input_path).name.replace(".pkl", f"_k{k}_spots_{cell_id}.parquet")
            spot_output_path = preprocess_dir / spot_fname
            spot_df.to_parquet(spot_output_path, index=False)
        print(f"Processed spot data saved for {len(spot_dfs)} cells. Files in {preprocess_dir}")


if __name__ == "__main__":
    main()
