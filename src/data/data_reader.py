import pandas as pd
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

    if config.name == "NIH3T3":
        if is_train:
            config.data_path = config.train_path
        else:
            config.data_path = config.val_path
        dataset = NIH3T3Dataset(config)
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
            collate_fn=dataset.collate_fn,
        )
        return dataloader
    else:
        raise NotImplementedError(config)


def collate_spatial_data(
    batch: list[tuple[torch.Tensor, ...]],
    gene_id_pad_value: int = 483,
    position_pad_value: float = -1.0,
) -> tuple[torch.Tensor, ...]:
    """
    `483` as the padding value for gene IDs and `-1.0` for both x and y coordinates.
    Args:
        batch: A list of tuples, where each tuple contains (gene_ids_tensor, coordinates_tensor, cell_mask).

    Returns:
        A tuple containing:
        - padded_gene_ids (torch.Tensor): Padded gene IDs (batch_size, max_len).
        - padded_coordinates (torch.Tensor): Padded coordinates (batch_size, max_len, 2).
        - cell_components (torch.Tensor): Stacked cell components (batch_size, cell_H, cell_W).
        - padding_mask (torch.Tensor): Boolean mask for padded elements (batch_size, max_len).
    """
    # Separate gene_ids and coordinates
    gene_ids_list = [item[0] for item in batch]
    coordinates_list = [item[1] for item in batch]
    cell_component_list = [item[2] for item in batch]

    # Pad gene_ids sequences
    padded_gene_ids = pad_sequence(
        gene_ids_list, batch_first=True, padding_value=gene_id_pad_value
    )

    # Create padding mask
    padding_mask = padded_gene_ids != gene_id_pad_value

    # Pad coordinates sequences
    max_len = padded_gene_ids.shape[1]
    batch_size = len(batch)
    padded_coordinates = torch.full(
        (batch_size, max_len, 2), position_pad_value, dtype=torch.float
    )

    for i, pos_tensor in enumerate(coordinates_list):
        seq_len = pos_tensor.shape[0]
        padded_coordinates[i, :seq_len, :] = pos_tensor
    cell_components = (
        torch.stack(cell_component_list, dim=0)
        if cell_component_list[0] is not None
        else None
    )
    return padded_gene_ids, padded_coordinates, cell_components, padding_mask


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
        gene_ids = torch.tensor(
            [self.gene_to_idx[gene] for gene in cell_df["gene"]], dtype=torch.long
        )

        # Get pattern labels
        patterns = torch.tensor(cell_df[self.pattern_columns].values, dtype=torch.float)

        return gene_ids, coords, patterns

    def collate_fn(self, batch):
        gene_ids_list = [item[0] for item in batch]
        coordinates_list = [item[1] for item in batch]
        patterns_list = [item[2] for item in batch]

        # Pad gene_ids sequences
        gene_id_pad_value = len(self.gene_to_idx)
        padded_gene_ids = pad_sequence(
            gene_ids_list, batch_first=True, padding_value=gene_id_pad_value
        )

        # Create padding mask
        padding_mask = padded_gene_ids != gene_id_pad_value

        # Pad coordinates and patterns sequences
        max_len = padded_gene_ids.shape[1]
        batch_size = len(batch)
        position_pad_value = -1.0
        padded_coordinates = torch.full(
            (batch_size, max_len, 2), position_pad_value, dtype=torch.float
        )
        padded_patterns = torch.full(
            (batch_size, max_len, len(self.pattern_columns)), 0.0, dtype=torch.float
        )

        for i, (pos_tensor, pat_tensor) in enumerate(
            zip(coordinates_list, patterns_list)
        ):
            seq_len = pos_tensor.shape[0]
            padded_coordinates[i, :seq_len, :] = pos_tensor
            padded_patterns[i, :seq_len, :] = pat_tensor

        return padded_gene_ids, padded_coordinates, padded_patterns, padding_mask


class U2OSDataset(Dataset):
    def __init__(self):
        super().__init__()

    def __getitem__(self, index):
        return super().__getitem__(index)


class CosMxLungDataset(Dataset):
    def __init__(self):
        super().__init__()

    def __getitem__(self, index):
        return super().__getitem__(index)
