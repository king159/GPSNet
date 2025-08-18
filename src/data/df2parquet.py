import pickle

import numpy as np
import pandas as pd


def process_group(group, gene_to_idx):
    # Create multi-label hot array
    num_genes = len(gene_to_idx)
    multi_label_hot = np.zeros((num_genes, 3), dtype=np.int32)

    # Group by gene and sum the labels for efficiency
    gene_groups = group.groupby("gene")[["Nuclear", "Membrane", "Cytoplasmic"]].sum()

    # Filter for genes that are in our master gene list
    valid_genes = gene_groups.index[gene_groups.index.isin(gene_to_idx)]
    indices = [gene_to_idx[gene] for gene in valid_genes]

    # Update multi_label_hot using the calculated sums
    if indices:
        multi_label_hot[indices] = gene_groups.loc[valid_genes].values

    # Aggregate to a single row
    aggregated_data = {
        "cell_index": group["cell_index"].iloc[0],
        "x_global_px": group["x_global_px"].tolist(),
        "y_global_px": group["y_global_px"].tolist(),
        "Nuclear": group["Nuclear"].tolist(),
        "Membrane": group["Membrane"].tolist(),
        "Cytoplasmic": group["Cytoplasmic"].tolist(),
        "gene": group["gene"].tolist(),
        "multi_label": multi_label_hot.flatten().tolist(),
    }
    return pd.Series(aggregated_data)


def main():
    """
    Main function to load data, process it, and save to parquet.
    """
    input_path = "/research/d7/gds/jhwang24/data/kongzhuan2/CosMx_Lung5_Rep1/spot_dataframe.pkl"
    df = pd.read_pickle(input_path)
    # remove all cell_ID == 0
    df = df[df["cell_ID"] != 0]
    # normalize by mean-std
    mean_x = df["x_global_px"].mean()
    mean_y = df["y_global_px"].mean()
    std_x = df["x_global_px"].std()
    std_y = df["y_global_px"].std()
    df["x_global_px"] = (df["x_global_px"] - mean_x) / (std_x + 1e-8)
    df["y_global_px"] = (df["y_global_px"] - mean_y) / (std_y + 1e-8)

    # Load metadata for gene order
    metadata_path = "/research/d7/gds/jhwang24/data/kongzhuan2/CosMx_Lung5_Rep1/metadata.pkl"
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
    genes_ordered = metadata["genes"]
    gene_to_idx = {gene: i for i, gene in enumerate(genes_ordered)}

    # group by cell_index
    df = df.groupby("cell_index").apply(process_group, gene_to_idx=gene_to_idx)

    # Save to parquet file
    output_path = input_path.replace(".pkl", ".parquet")
    df.to_parquet(output_path, index=False)
    print(f"Processed data saved to {output_path}")


if __name__ == "__main__":
    main()
