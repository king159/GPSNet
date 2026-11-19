"""Read and batch prepared cell and molecule Parquet files."""

import functools

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT


def collate_spatial_data(
    batch: list[tuple[torch.Tensor, ...]],
    gene_id_pad_value: int,
    position_pad_value: float,
    k,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad coordinates, gene IDs, and fixed-width neighbor indices for a batch."""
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
        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            k=self.k,
        )

    def __len__(self):
        return len(self.table)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
