import torch

from src.evaluation.evaluator import SpatialEvaluator


if __name__ == "__main__":
    # Initialize evaluator
    evaluator = SpatialEvaluator()

    # Test data as specified in the original example
    gt_coordinates = torch.randn(100, 2)  # Example ground truth coordinates
    pred_coordinates = torch.randn(100, 2)  # Example predicted coordinates
    gene_names = torch.randint(0, 10, (100,))  # Example gene class names as integers

    # Test individual metrics
    print("\n=== Testing Pairwise Chamfer Distance ===")
    cd_results = evaluator.cd4one_cell(gt_coordinates, pred_coordinates, gene_names)
    print(f"CD Results: {cd_results}")

    print("\n=== Testing Pairwise EMD ===")
    emd_results = evaluator.emd4one_cell(gt_coordinates, pred_coordinates, gene_names)
    print(f"EMD Results: {emd_results}")

    print("\n=== Testing k-NN Accuracy ===")
    nna_cd_results = evaluator.kNNA4one_cell(gt_coordinates, pred_coordinates, gene_names)
    print(f"KNNA Results: {nna_cd_results}")
