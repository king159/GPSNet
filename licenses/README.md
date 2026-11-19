# Third-party code notices

- `src/models/pointfish.py` adapts the PointFISH architecture and implementation for PyTorch and two-dimensional RNA coordinates. [PointFISH source](https://github.com/Henley13/PointFISH) · [BSD-3-Clause notice](PointFISH-BSD-3-Clause.txt)
- `src/models/ptv3/` adapts Point Transformer V3 for benchmark cell point clouds. The adaptation includes voxel coalescing, deterministic evaluation and compatibility changes for sparse-convolution execution. [Point Transformer V3 source](https://github.com/Pointcept/PointTransformerV3) · [CC BY-NC 4.0 terms](PointTransformerV3-CC-BY-NC-4.0.txt)
- `src/models/ptv3/serialization/z_order.py` includes octree Morton encoding by Peng-Shuai Wang. [OCNN source](https://github.com/octree-nn/ocnn-pytorch) · [MIT notice](OCNN-MIT.txt)
- `src/models/ptv3/serialization/hilbert.py` adapts the NumPy Hilbert Curve implementation through Point Transformer V3. [NumPy Hilbert Curve source](https://github.com/PrincetonLIPS/numpy-hilbert-curve) · [MIT notice](Numpy-Hilbert-Curve-MIT.txt)
