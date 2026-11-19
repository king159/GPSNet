"""Input paths for the legacy pickle-based preparation workflow."""

import os
from pathlib import Path


LEGACY_DATA_ROOT = Path(os.environ.get("GPSNET_LEGACY_DATA_ROOT", "data/legacy"))

SEQFISH_SPOT = str(LEGACY_DATA_ROOT / "bento/seqfish+_processed_1.pkl")
SEQFISH_CELL_COUNT = str(LEGACY_DATA_ROOT / "bento/seqfish_count.pkl")
SEQFISH_METADATA = str(LEGACY_DATA_ROOT / "bento/seqfish_metadata.pkl")

MERFISH_SPOT = str(LEGACY_DATA_ROOT / "bento/merfish_processed_1.pkl")
MERFISH_CELL_COUNT = str(LEGACY_DATA_ROOT / "bento/merfish_count.pkl")
MERFISH_METADATA = str(LEGACY_DATA_ROOT / "bento/merfish_metadata.pkl")

COSMX_SPOT = str(LEGACY_DATA_ROOT / "CosMx/spot_dataframe.pkl")
COSMX_CELL_COUNT = str(LEGACY_DATA_ROOT / "CosMx/count.pkl")
COSMX_METADATA = str(LEGACY_DATA_ROOT / "CosMx/metadata.pkl")
