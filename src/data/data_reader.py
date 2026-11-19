import functools

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .df2parquet import process_group4cosmx_lung, process_group4nih3t3, process_group4u2os
from .gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT


def get_dataloader(config, is_train: bool = True, **kwargs) -> DataLoader:
    """Factory function to get the appropriate dataset / dataloader.

        Three modes are supported:
    - Parquet mode (default, backward compatible): expects *_cells.parquet files
        via `config.train_path` / `config.val_path`.
    - Raw mode (set `config.use_raw_input = True`): expects original
        pickled dataframe via
        `config.train_input_path` / `config.val_input_path`.
    - AnnData mode (set `config.use_anndata_input = True`): expects a single
        .h5ad produced by `src/data/df2anndata.py` via
        `config.train_h5ad_path` / `config.val_h5ad_path`.
    """

    use_raw = getattr(config, "use_raw_input", False)
    use_anndata = getattr(config, "use_anndata_input", False)

    if use_raw and use_anndata:
        raise ValueError("Only one of config.use_raw_input / config.use_anndata_input can be True")

    if use_raw:
        dataset_cls = RawSpatialGeneDataset
        if is_train:
            config.input_path = config.train_input_path
            batch_size = config.per_gpu_batch_size
            drop_last = True
            shuffle = True
        else:
            config.input_path = config.val_input_path
            batch_size = config.val_per_gpu_batch_size
            drop_last = True
            shuffle = False
    elif use_anndata:
        dataset_cls = AnnDataSpatialGeneDataset
        if is_train:
            config.h5ad_path = config.train_h5ad_path
            batch_size = config.per_gpu_batch_size
            drop_last = True
            shuffle = True
        else:
            config.h5ad_path = config.val_h5ad_path
            batch_size = config.val_per_gpu_batch_size
            drop_last = False
            shuffle = False
    else:
        dataset_cls = SpatialGeneDataset
        if is_train:
            config.data_path = config.train_path
            batch_size = config.per_gpu_batch_size
            drop_last = True
            shuffle = True
        else:
            config.data_path = config.val_path
            batch_size = config.val_per_gpu_batch_size
            drop_last = False
            shuffle = False

    dataset = dataset_cls(config)

    num_workers = config.num_workers

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=getattr(dataset, "collate_fn", None),
    )
    return dataloader


def collate_spatial_data(
    batch: list[tuple[torch.Tensor, ...]],
    gene_id_pad_value: int,
    position_pad_value: float,
    k,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pads a batch of spatial gene data.
    Args:
        batch: List of (gene_ids, coords, labels, knn_indices) tuples.
        gene_id_pad_value: padding value for gene IDs (passed in from dataset).
        position_pad_value: padding value for coordinates.
        k: number of nearest neighbors.
    Returns:
        padded_gene_ids: LongTensor of shape (B, L)
        padded_coordinates: FloatTensor of shape (B, L, 2)
        stacked_labels: Tensor of shape (B, L, num_multi_labels)
        padding_mask: BoolTensor of shape (B, L)
                padded_knn_indices:
                    - if k is int: LongTensor of shape (B, L, k)
                    - if k is float (radius): LongTensor of shape (B, L, D) where D=max degree in batch
                    - if k == "full": None
    """
    # unpack batch
    gene_ids_list = [item[0] for item in batch]
    coordinates_list = [item[1] for item in batch]
    label_list = [item[2] for item in batch]
    knn_indices_list = [item[3] for item in batch]

    # pad gene IDs and build mask
    padded_gene_ids = pad_sequence(gene_ids_list, batch_first=True, padding_value=gene_id_pad_value)
    padding_mask = padded_gene_ids != gene_id_pad_value

    # pad coordinates to same length
    batch_size, max_len = len(batch), padded_gene_ids.size(1)
    padded_coordinates = torch.full((batch_size, max_len, 2), fill_value=position_pad_value, dtype=torch.float)
    k_int = int(k)
    padded_knn_indices = torch.full((batch_size, max_len, k_int), fill_value=-1, dtype=torch.long)
    for i, (coords, indices) in enumerate(zip(coordinates_list, knn_indices_list)):
        seq_len = coords.size(0)
        padded_coordinates[i, :seq_len] = coords
        if indices is None:
            continue
        padded_knn_indices[i, :seq_len] = indices

    # stack labels along batch dim, no need pad
    stacked_labels = torch.stack(label_list, dim=0)

    return padded_gene_ids, padded_coordinates, stacked_labels, padding_mask, padded_knn_indices


class SpatialGeneDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.mode = config.name
        self.data_path = config.data_path
        self.cell_file_path = self.data_path[0]
        self.spot_file_base_path = self.cell_file_path.replace("_cells.parquet", "_spots_")
        self.k = getattr(config, "knn", 32)
        self.load_knn = getattr(config, "load_knn", True)

        if self.mode == "Lung":
            self.gene_to_idx = LUNG_GENE2INT
        elif self.mode == "NIH3T3":
            self.gene_to_idx = NIH3T3_GENE2INT
        elif self.mode == "U2OS":
            self.gene_to_idx = U2OS_GENE2INT

        self.gene_id_pad_value: int = len(self.gene_to_idx)
        self.position_pad_value: float = -1.0

        # Dataset-specific labels
        if config.name in ["NIH3T3", "U2OS"]:
            self.multi_labels: list = ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]
        elif config.name == "Lung":
            self.multi_labels: list = ["Nuclear", "Membrane", "Cytoplasmic"]
        else:
            raise ValueError(f"Unknown dataset name: {config.name}")

        self.table = pq.read_table(self.cell_file_path, memory_map=True)
        # filter the self.table to only include rows with cell_id in ["10_1038", "10_2207", "28_1475"]
        # if getattr(config, "test", False):
        #     import pyarrow as pa
        #     import pyarrow.compute as pc

        #     desired = ["1-1"]
        #     mask = pc.is_in(self.table["cell_id"], value_set=pa.array(desired))
        #     self.table = self.table.filter(mask)
        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self):
        return len(self.table)

    def _load_item(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Get cell metadata
        cell_slice = self.table.slice(idx, 1)
        cell_id = cell_slice["cell_id"][0].as_py()
        labels = (
            torch.tensor(cell_slice["multi_label"][0].as_py(), dtype=torch.long)
            .reshape(len(self.gene_to_idx), len(self.multi_labels))
            .contiguous()
        )

        # Load spot data for the given cell
        spot_file_path = f"{self.spot_file_base_path}{cell_id}.parquet"
        columns = ["x", "y", "gene"]
        if self.load_knn and self.k != "full":
            columns.append("knn_indices")
        spot_table = pq.read_table(spot_file_path, columns=columns)

        # build (n,2) coordinates
        x_coords = spot_table["x"].to_numpy()
        y_coords = spot_table["y"].to_numpy()
        coords = torch.tensor(np.stack([x_coords, y_coords], axis=1), dtype=torch.float)

        # get gene ids
        genes = spot_table["gene"].to_pylist()
        gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

        # get knn indices
        knn_indices = None
        if self.load_knn and self.k != "full":
            knn_array = spot_table["knn_indices"].to_numpy(zero_copy_only=False)
            knn_array = np.stack(list(knn_array))
            knn_indices = torch.tensor(knn_array, dtype=torch.long)[:, : self.k]

        return gene_ids, coords, labels, knn_indices

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._load_item(idx)


class RawSpatialGeneDataset(Dataset):
    """Dataset that reads directly from raw pickled dataframe + metadata.

    This mirrors the preprocessing logic in `df2parquet.py` but keeps
    everything in memory instead of writing intermediate parquet files.
    """

    def __init__(self, config):
        self.config = config
        self.input_path = config.input_path
        self.k = getattr(config, "knn", 32)

        # Dataset name determines label layout and processing function
        self.mode = config.name
        self.position_pad_value: float = -1.0

        if self.mode in ["NIH3T3", "U2OS"]:
            self.multi_labels: list = ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]
        elif self.mode == "Lung":
            self.multi_labels: list = ["Nuclear", "Membrane", "Cytoplasmic"]
        else:
            raise ValueError(f"Unknown dataset name: {self.mode}")

        df = pd.read_pickle(self.input_path)

        if self.mode == "Lung":
            df = df[df["cell_ID"] != 0]
            group_key = "cell_index"
            process_func = process_group4cosmx_lung
            group_kwargs = {"observed": True}
            self.gene_to_idx = LUNG_GENE2INT
        elif self.mode == "NIH3T3":
            group_key = "cell"
            process_func = process_group4nih3t3
            group_kwargs = {"observed": True}
            self.gene_to_idx = NIH3T3_GENE2INT
        elif self.mode == "U2OS":
            group_key = "cell"
            process_func = process_group4u2os
            group_kwargs = {}
            self.gene_to_idx = U2OS_GENE2INT

        self.gene_id_pad_value: int = len(self.gene_to_idx)
        groups = list(df.groupby(group_key, **group_kwargs))

        self.cells: list[dict] = []

        for _, group in groups:
            # df2parquet CosMx path assumes integer k; if we plan to compute radius/full
            # neighborhoods ourselves, pass k=0 to skip kNN work.
            if isinstance(self.k, float) or self.k == "full":
                k_for_process = 0
            else:
                k_for_process = int(self.k)

            cell_data, spot_df = process_func(group, gene_to_idx=self.gene_to_idx, k=k_for_process)
            if cell_data is None or spot_df is None or spot_df.empty:
                continue

            multi_label_flat = np.array(cell_data["multi_label"], dtype=np.int32)
            labels = (
                torch.tensor(multi_label_flat, dtype=torch.long)
                .reshape(len(self.gene_to_idx), len(self.multi_labels))
                .contiguous()
            )

            coords = torch.tensor(spot_df[["x", "y"]].values, dtype=torch.float)

            genes = spot_df["gene"].tolist()
            gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

            # Neighbor relations
            if isinstance(self.k, float):
                # Radius-based neighborhood: build from coords here
                coords_np = coords.numpy()
                tree = cKDTree(coords_np)
                # query_ball_point returns a list of variable-length index lists
                radius_neighbors = tree.query_ball_point(coords_np, r=self.k)
                # Represent as a padded 2D tensor of indices with -1 padding
                max_deg = max(len(nbs) for nbs in radius_neighbors) if radius_neighbors else 0
                if max_deg == 0:
                    knn_indices = torch.full((coords.shape[0], 0), -1, dtype=torch.long)
                else:
                    knn_indices = torch.full((coords.shape[0], max_deg), -1, dtype=torch.long)
                    for i, nbs in enumerate(radius_neighbors):
                        if not nbs:
                            continue
                        knn_indices[i, : len(nbs)] = torch.tensor(nbs, dtype=torch.long)
            elif self.k != "full":
                # knn-based neighborhood
                knn_array = np.stack(list(spot_df["knn_indices"].to_numpy()))
                knn_indices = torch.tensor(knn_array, dtype=torch.long)[:, : self.k]
            else:
                # Full neighborhood (no restriction)
                knn_indices = None

            self.cells.append(
                {
                    "cell_id": cell_data["cell_id"],
                    "labels": labels,
                    "coords": coords,
                    "gene_ids": gene_ids,
                    "knn_indices": knn_indices,
                }
            )

        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.cells[idx]
        return item["gene_ids"], item["coords"], item["labels"], item["knn_indices"]
