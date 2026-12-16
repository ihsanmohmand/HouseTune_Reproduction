
import sys
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from config import IMAGE_DIR, LAYOUT_DIR, PROCESSED_DIR

PAIRED_DIR = PROCESSED_DIR / "paired_data"
PAIRED_DIR.mkdir(parents=True, exist_ok=True)

# Only our five existing samples
SAMPLE_IDS = ["0", "1", "2", "10", "11"]

for sample_id in SAMPLE_IDS:

    image_path = IMAGE_DIR / f"{sample_id}.png"
    json_path = LAYOUT_DIR / f"{sample_id}.json"

    if not image_path.exists():
        print(f"Image missing: {image_path.name}")
        continue

    if not json_path.exists():
        print(f"JSON missing: {json_path.name}")
        continue

    sample_dir = PAIRED_DIR / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Copy original image without modification
    shutil.copy2(
        image_path,
        sample_dir / "image.png"
    )

    # Copy original JSON without modification
    shutil.copy2(
        json_path,
        sample_dir / "layout.json"
    )

    print(f"Sample {sample_id} paired successfully!")

print("\nOriginal image-JSON pairing completed!")
