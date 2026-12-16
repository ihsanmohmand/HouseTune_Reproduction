from pathlib import Path
# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset directories
DATA_DIR = BASE_DIR / "data"
RPLAN_DIR = DATA_DIR / "rplan"
IMAGE_DIR = RPLAN_DIR / "images"

# Processed data directory
PROCESSED_DIR = DATA_DIR / "processed"

# Output directories
OUTPUT_DIR = BASE_DIR / "outputs"
DESCRIPTION_DIR = OUTPUT_DIR / "descriptions"
LAYOUT_DIR = OUTPUT_DIR / "layouts"
GENERATED_DIR = OUTPUT_DIR / "generated"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
