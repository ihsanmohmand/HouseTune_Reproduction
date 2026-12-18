
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PAIRED_DIR = BASE_DIR / "data" / "processed" / "paired_data"

IMAGE_SIZE = (224, 224)


# ==========================================
# 2. IMAGE TRANSFORMATION
# ==========================================

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image = np.array(image, dtype=np.float32) / 255.0
    image = (image * 2.0) - 1.0

    image = torch.from_numpy(image).permute(2, 0, 1)

    return image


# ==========================================
# 3. CUSTOM DATASET
# ==========================================

class FloorPlanDataset(Dataset):

    def __init__(self, paired_dir):

        self.paired_dir = Path(paired_dir)

        print("Looking for dataset at:", self.paired_dir)

        if not self.paired_dir.exists():
            raise FileNotFoundError(
                f"Paired data folder does not exist: {self.paired_dir}"
            )

        self.samples = []

        # Find numbered sample folders
        sample_dirs = sorted(
            [
                folder for folder in self.paired_dir.iterdir()
                if folder.is_dir()
            ],
            key=lambda folder: int(folder.name)
            if folder.name.isdigit() else float("inf")
        )

        print("Folders found:", len(sample_dirs))

        # Find valid image-JSON pairs
        for folder in sample_dirs:

            image_path = folder / "image.png"
            json_path = folder / "layout.json"

            if image_path.is_file() and json_path.is_file():

                self.samples.append({
                    "image": image_path,
                    "json": json_path
                })

            else:
                print("Incomplete pair:", folder.name)

        if not self.samples:
            raise ValueError(
                "No valid image-JSON pairs found. Check filenames."
            )

        # Find maximum number of rooms
        self.max_rooms = 0

        for sample in self.samples:

            with open(sample["json"], "r", encoding="utf-8") as file:

                layout_data = json.load(file)

            if "rooms" not in layout_data:
                raise ValueError(
                    f"Missing rooms key: {sample['json']}"
                )

            self.max_rooms = max(
                self.max_rooms,
                len(layout_data["rooms"])
            )

        print("Total paired samples:", len(self.samples))
        print("Maximum rooms:", self.max_rooms)


    # Total number of training samples
    def __len__(self):

        return len(self.samples)


    # Load one image-JSON pair
    def __getitem__(self, index):

        sample = self.samples[index]

        # ----------------------------------
        # A. LOAD IMAGE
        # ----------------------------------

        image = preprocess_image(sample["image"])

        # ----------------------------------
        # B. LOAD JSON
        # ----------------------------------

        with open(sample["json"], "r", encoding="utf-8") as file:

            layout_data = json.load(file)

        rooms = layout_data["rooms"]

        # ----------------------------------
        # C. EXTRACT ROOM COORDINATES
        # ----------------------------------

        numerical_layout = []

        for room in rooms:

            x = room["position"]["x"]
            y = room["position"]["y"]

            width = room["dimensions"]["width"]
            height = room["dimensions"]["height"]

            numerical_layout.append([
                x, y, width, height
            ])

        layout = torch.tensor(
            numerical_layout,
            dtype=torch.float32
        )

        # ----------------------------------
        # D. PAD LAYOUT
        # ----------------------------------

        room_count = len(rooms)

        padded_layout = torch.zeros(
            self.max_rooms, 4,
            dtype=torch.float32
        )

        padded_layout[:room_count] = layout

        # ----------------------------------
        # E. CREATE ROOM MASK
        # ----------------------------------

        room_mask = torch.zeros(
            self.max_rooms,
            dtype=torch.float32
        )

        room_mask[:room_count] = 1.0

        return image, padded_layout, room_mask


# ==========================================
# 4. TEST DATASET
# ==========================================

if __name__ == "__main__":

    # Create dataset
    dataset = FloorPlanDataset(PAIRED_DIR)

    print("\nDataset length:", len(dataset))

    # Inspect one sample
    image, layout, mask = dataset[0]

    print("\n========== FIRST SAMPLE ==========")

    print("Image shape:", image.shape)
    print("Layout shape:", layout.shape)
    print("Room mask:", mask)

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True
    )

    # Get one batch
    images, layouts, masks = next(iter(dataloader))

    print("\n========== FIRST BATCH ==========")

    print("Images shape:", images.shape)
    print("Layouts shape:", layouts.shape)
    print("Masks shape:", masks.shape)
