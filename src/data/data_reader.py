import functools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def get_dataloader(config, is_train: bool = True, **kwargs) -> DataLoader:
    """
    Factory function to get the appropriate dataset class based on the name.
    Args:
        name (str): The name of the dataset.
        **kwargs: Additional arguments to pass to the dataset class.
    Returns:
        Dataset: An instance of the specified dataset class.
    """
    if is_train:
        config.data_path = config.train_path
    else:
        config.data_path = config.val_path

    if config.name == "NIH3T3":
        dataset = NIH3T3Dataset(config)
    elif config.name == "COSMX_Lung":
        dataset = CosMxLungDataset(config)
    elif config.name == "U2OS":
        dataset = U2OSDataset(config)
    else:
        raise NotImplementedError(config)

    num_workers = config.num_workers
    batch_size = config.per_gpu_batch_size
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
    num_multi_labels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pads a batch of spatial gene data.
    Args:
        batch: List of (gene_ids, coords, labels) tuples.
        gene_id_pad_value: padding value for gene IDs (passed in from dataset).
        position_pad_value: padding value for coordinates.
        num_multi_labels: number of multi‐label dimensions.
    Returns:
        padded_gene_ids: LongTensor of shape (B, L)
        padded_coordinates: FloatTensor of shape (B, L, 2)
        stacked_labels: Tensor of shape (B, L, num_multi_labels)
        padding_mask: BoolTensor of shape (B, L)
    """
    # unpack batch
    gene_ids_list = [item[0] for item in batch]
    coordinates_list = [item[1] for item in batch]
    label_list = [item[2] for item in batch]

    # pad gene IDs and build mask
    padded_gene_ids = pad_sequence(gene_ids_list, batch_first=True, padding_value=gene_id_pad_value)
    padding_mask = padded_gene_ids != gene_id_pad_value

    # pad coordinates to same length
    batch_size, max_len = len(batch), padded_gene_ids.size(1)
    padded_coordinates = torch.full((batch_size, max_len, 2), fill_value=position_pad_value, dtype=torch.float)
    for i, coords in enumerate(coordinates_list):
        seq_len = coords.size(0)
        padded_coordinates[i, :seq_len] = coords

    # stack labels along batch dim
    stacked_labels = torch.stack(label_list, dim=0)

    return padded_gene_ids, padded_coordinates, stacked_labels, padding_mask


class NIH3T3Dataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.data_path = config.data_path
        self.df = pd.read_pickle(self.data_path)

        # Group by cell
        self.grouped = self.df.groupby("cell")
        self.cell_names = list(self.grouped.groups.keys())

        # Create gene to index mapping
        self.genes = sorted(self.df["gene"].unique())
        self.gene_to_idx = {gene: i for i, gene in enumerate(self.genes)}
        self.pattern_columns = [
            "cell_edge",
            "cytoplasmic",
            "nuclear",
            "nuclear_edge",
            "none",
        ]

    def __len__(self):
        return len(self.cell_names)

    def __getitem__(self, idx):
        cell_name = self.cell_names[idx]
        cell_df = self.grouped.get_group(cell_name)

        # Get coordinates
        coords = torch.tensor(cell_df[["x", "y"]].values, dtype=torch.float)

        # Get gene IDs
        gene_ids = torch.tensor([self.gene_to_idx[gene] for gene in cell_df["gene"]], dtype=torch.long)

        # Get pattern labels
        patterns = torch.tensor(cell_df[self.pattern_columns].values, dtype=torch.float)

        return gene_ids, coords, patterns


class U2OSDataset(Dataset):
    def __init__(self, config):
        super().__init__()

    def __getitem__(self, index):
        return super().__getitem__(index)


class CosMxLungDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.data_path = config.data_path
        if len(self.data_path) == 1:
            self.table: pa.Table = pq.read_table(self.data_path[0], memory_map=True)
        else:
            self.dataset = ds.dataset(self.data_path, format="parquet")
            self.table = self.dataset.to_table()

        self.genes = pd.read_pickle(config.meta_path)["genes"]
        self.gene_to_idx = {gene: i for i, gene in enumerate(self.genes)}

        self.gene_id_pad_value: int = len(self.genes)
        self.position_pad_value: float = -1.0
        self.multi_labels: list = ["Nuclear", "Membrane", "Cytoplasmic"]

        self.collate_fn = functools.partial(
            collate_spatial_data,
            gene_id_pad_value=self.gene_id_pad_value,
            position_pad_value=self.position_pad_value,
            num_multi_labels=len(self.multi_labels),
        )

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, idx) -> tuple[torch.Tensor, ...]:
        row_slice = self.table.slice(idx, 1)

        # build (n,2) coordinates
        x_coords = row_slice["x_global_px"][0].as_py()
        y_coords = row_slice["y_global_px"][0].as_py()
        coords = torch.tensor(np.stack([x_coords, y_coords], axis=1), dtype=torch.float)

        # get gene ids
        genes = row_slice["gene"][0].as_py()
        gene_ids = torch.tensor([self.gene_to_idx[g] for g in genes], dtype=torch.long)

        # collect multi‐labels
        labels = (
            torch.tensor(row_slice["multi_label"][0].as_py(), dtype=torch.long)
            .reshape(len(self.genes), len(self.multi_labels))
            .contiguous()
        )

        return gene_ids, coords, labels
