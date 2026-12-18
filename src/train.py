
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.dataset import FloorPlanDataset, PAIRED_DIR
from src.model import ConditionalDiffusion


# ==========================================
# 1. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD DATASET
# ==========================================

dataset = FloorPlanDataset(PAIRED_DIR)

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

print("Total samples:", len(dataset))


# ==========================================
# 3. CREATE MODEL
# ==========================================

diffusion = ConditionalDiffusion(
    timesteps=1000
).to(device)


# ==========================================
# 4. CREATE OPTIMIZER
# ==========================================

optimizer = torch.optim.Adam(
    diffusion.parameters(),
    lr=0.0001
)


# ==========================================
# 5. TRAINING CONFIGURATION
# ==========================================

epochs = 20


# ==========================================
# 6. TRAINING LOOP
# ==========================================

for epoch in range(epochs):

    diffusion.train()

    total_loss = 0.0

    for images, layouts, masks in dataloader:

        images = images.to(device)
        layouts = layouts.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        loss = diffusion.training_loss(
            images,
            layouts,
            masks
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(dataloader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.6f}"
    )


# ==========================================
# 7. SAVE TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = OUTPUT_DIR / "conditional_diffusion.pth"

torch.save(
    diffusion.state_dict(),
    MODEL_PATH
)

print("\nTraining completed!")
print("Model saved at:", MODEL_PATH)
