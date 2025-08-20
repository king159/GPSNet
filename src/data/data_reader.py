import functools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def get_dataloader(config, is_train: bool = True, **kwargs) -> DataLoader:
    """
    Factory function to get the appropriate dataset class based on the name.
    Args:
        name (str): The name of the dataset.
        is_train (bool): Whether the dataset is for training or validation.
        **kwargs: Additional arguments to pass to the dataset class.
    Returns:
        Dataset: An instance of the specified dataset class.
    """
    if is_train:
        config.data_path = config.train_path
        batch_size = config.per_gpu_batch_size
    else:
        config.data_path = config.val_path
        batch_size = config.val_per_gpu_batch_size

    if config.name == "NIH3T3":
        dataset = NIH3T3Dataset(config)
    elif config.name == "CosMx_Lung":
        dataset = CosMxLungDataset(config)
    elif config.name == "U2OS":
        dataset = U2OSDataset(config)
    else:
        raise NotImplementedError(config)

    num_workers = config.num_workers

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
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
    k: int,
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
        padded_knn_indices: LongTensor of shape (B, L, k)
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
    padded_knn_indices = torch.full((batch_size, max_len, k), fill_value=-1, dtype=torch.long)
    for i, (coords, indices) in enumerate(zip(coordinates_list, knn_indices_list)):
        seq_len = coords.size(0)
        padded_coordinates[i, :seq_len] = coords
        padded_knn_indices[i, :seq_len] = indices

    # stack labels along batch dim, no need pad
    stacked_labels = torch.stack(label_list, dim=0)

    return padded_gene_ids, padded_coordinates, stacked_labels, padding_mask, padded_knn_indices


class NIH3T3Dataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.data_path = config.data_path
        # The path to the cell metadata file, e.g., '..._cells.parquet'
        self.cell_file_path = self.data_path[0]
        self.table: pa.Table = pq.read_table(self.cell_file_path, memory_map=True)

        # The base path for spot files, e.g., '..._spots_'
        self.spot_file_base_path = self.cell_file_path.replace("_cells.parquet", "_spots_")
        self.k = getattr(config, "knn", 32)

        self.genes = pd.read_pickle(config.meta_path)["genes"]
        self.gene_to_idx = {gene: i for i, gene in enumerate(self.genes)}

        self.gene_id_pad_value: int = len(self.genes)
        self.position_pad_value: float = -1.0
        self.multi_labels: list = ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]

        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx) -> tuple[torch.Tensor, ...]:
        # Get cell metadata
        cell_slice = self.table.slice(idx, 1)
        cell_id = cell_slice["cell_id"][0].as_py()
        labels = (
            torch.tensor(cell_slice["multi_label"][0].as_py(), dtype=torch.long)
            .reshape(len(self.genes), len(self.multi_labels))
            .contiguous()
        )

        # Load spot data for the given cell
        spot_file_path = f"{self.spot_file_base_path}{cell_id}.parquet"
        spot_table = pq.read_table(spot_file_path)

        # build (n,2) coordinates
        x_coords = np.asarray(spot_table["x"].to_numpy())
        y_coords = np.asarray(spot_table["y"].to_numpy())
        coords = torch.tensor(np.stack([x_coords, y_coords], axis=1), dtype=torch.float)

        # get gene ids
        genes = spot_table["gene"].to_pylist()
        gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

        # get knn indices (convert list-of-lists -> numeric 2D array first)
        knn_list = spot_table["knn_indices"].to_pylist()
        knn_array = np.vstack([np.asarray(row, dtype=np.int64) for row in knn_list])
        knn_indices = torch.from_numpy(knn_array)

        return gene_ids, coords, labels, knn_indices


class U2OSDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.data_path = config.data_path
        # The path to the cell metadata file, e.g., '..._cells.parquet'
        self.cell_file_path = self.data_path[0]
        self.table: pa.Table = pq.read_table(self.cell_file_path, memory_map=True)

        # The base path for spot files, e.g., '..._spots_'
        self.spot_file_base_path = self.cell_file_path.replace("_cells.parquet", "_spots_")
        self.k = getattr(config, "knn", 32)

        self.genes = pd.read_pickle(config.meta_path)["genes"]
        self.gene_to_idx = {gene: i for i, gene in enumerate(self.genes)}

        self.gene_id_pad_value: int = len(self.genes)
        self.position_pad_value: float = -1.0
        self.multi_labels: list = ["Nuclear", "Membrane", "Cytoplasmic"]

        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx) -> tuple[torch.Tensor, ...]:
        # Get cell metadata
        cell_slice = self.table.slice(idx, 1)
        cell_id = cell_slice["cell_id"][0].as_py()
        labels = (
            torch.tensor(cell_slice["multi_label"][0].as_py(), dtype=torch.long)
            .reshape(len(self.genes), len(self.multi_labels))
            .contiguous()
        )

        # Load spot data for the given cell
        spot_file_path = f"{self.spot_file_base_path}{cell_id}.parquet"
        spot_table = pq.read_table(spot_file_path)

        # build (n,2) coordinates
        x_coords = np.asarray(spot_table["x"].to_numpy())
        y_coords = np.asarray(spot_table["y"].to_numpy())
        coords = torch.tensor(np.stack([x_coords, y_coords], axis=1), dtype=torch.float)

        # get gene ids
        genes = spot_table["gene"].to_pylist()
        gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

        # get knn indices (convert list-of-lists -> numeric 2D array first)
        knn_list = spot_table["knn_indices"].to_pylist()
        knn_array = np.asarray([np.asarray(row, dtype=np.int64) for row in knn_list], dtype=np.int64)
        knn_indices = torch.tensor(knn_array, dtype=torch.long)

        return gene_ids, coords, labels, knn_indices


class CosMxLungDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.data_path = config.data_path
        # The path to the cell metadata file, e.g., '..._cells.parquet'
        self.cell_file_path = self.data_path[0]
        self.table: pa.Table = pq.read_table(self.cell_file_path, memory_map=True)

        # The base path for spot files, e.g., '..._spots_'
        self.spot_file_base_path = self.cell_file_path.replace("_cells.parquet", "_spots_")
        self.k = getattr(config, "knn", 32)

        self.genes = pd.read_pickle(config.meta_path)["genes"]
        self.gene_to_idx = {gene: i for i, gene in enumerate(self.genes)}

        self.gene_id_pad_value: int = len(self.genes)
        self.position_pad_value: float = -1.0
        self.multi_labels: list = ["Nuclear", "Membrane", "Cytoplasmic"]

        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx) -> tuple[torch.Tensor, ...]:
        # Get cell metadata
        cell_slice = self.table.slice(idx, 1)
        cell_id = cell_slice["cell_id"][0].as_py()
        labels = (
            torch.tensor(cell_slice["multi_label"][0].as_py(), dtype=torch.long)
            .reshape(len(self.genes), len(self.multi_labels))
            .contiguous()
        )

        # Load spot data for the given cell
        spot_file_path = f"{self.spot_file_base_path}{cell_id}.parquet"
        spot_table = pq.read_table(spot_file_path)

        # build (n,2) coordinates
        x_coords = np.asarray(spot_table["x"].to_numpy())
        y_coords = np.asarray(spot_table["y"].to_numpy())
        coords = torch.tensor(np.stack([x_coords, y_coords], axis=1), dtype=torch.float)

        # get gene ids
        genes = spot_table["gene"].to_pylist()
        gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

        # get knn indices (convert list-of-lists -> numeric 2D array first)
        knn_list = spot_table["knn_indices"].to_pylist()
        knn_array = np.asarray([np.asarray(row, dtype=np.int64) for row in knn_list], dtype=np.int64)
        knn_indices = torch.tensor(knn_array, dtype=torch.long)

        return gene_ids, coords, labels, knn_indices
