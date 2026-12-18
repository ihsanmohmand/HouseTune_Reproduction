
import json
import torch
from pathlib import Path
from PIL import Image

from src.description_to_json import description_to_json
from src.model import ConditionalDiffusion


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = BASE_DIR / "outputs" / "conditional_diffusion.pth"

OUTPUT_DIR = BASE_DIR / "outputs" / "generated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_ROOMS = 7
IMAGE_SIZE = 224
DDIM_STEPS = 50


# ==========================================
# 2. SELECT DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

diffusion = ConditionalDiffusion(timesteps=1000).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

diffusion.load_state_dict(checkpoint)

diffusion.eval()

print("Trained model loaded successfully!")


# ==========================================
# 4. GENERATE FLOOR PLAN
# ==========================================

def generate_floor_plan(description):

    # A. Description to JSON
    print("\nConverting description into JSON...")

    result = description_to_json(description)

    layout_data = json.loads(result)

    # Save generated JSON
    json_path = OUTPUT_DIR / "generated_layout.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(layout_data, file, indent=4)

    print("JSON saved:", json_path)


    # B. JSON to numerical layout

    rooms = layout_data["rooms"]

    if not rooms:
        raise ValueError("No rooms found in generated JSON.")

    if len(rooms) > MAX_ROOMS:
        raise ValueError(
            f"Your JSON contains {len(rooms)} rooms. "
            f"Maximum supported is {MAX_ROOMS}."
        )

    numerical_layout = []

    for room in rooms:

        x = room["position"]["x"]
        y = room["position"]["y"]

        width = room["dimensions"]["width"]
        height = room["dimensions"]["height"]

        numerical_layout.append([
            x,
            y,
            width,
            height
        ])


    # C. Create padded layout tensor

    room_count = len(rooms)

    layout = torch.zeros(MAX_ROOMS, 4)

    layout[:room_count] = torch.tensor(
        numerical_layout,
        dtype=torch.float32
    )


    # D. Create room mask

    room_mask = torch.zeros(MAX_ROOMS)

    room_mask[:room_count] = 1.0


    # E. Add batch dimension

    layout = layout.unsqueeze(0).to(device)

    room_mask = room_mask.unsqueeze(0).to(device)

    print("Layout tensor shape:", layout.shape)
    print("Room mask shape:", room_mask.shape)


    # F. Generate image using DDIM

    print(f"\nGenerating floor plan using {DDIM_STEPS} DDIM steps...")

    with torch.no_grad():

        generated_image = diffusion.sample_ddim(
            layout,
            room_mask,
            image_size=IMAGE_SIZE,
            steps=DDIM_STEPS
        )


    # G. Convert tensor to image

    image = generated_image[0].cpu()

    image = image.permute(1, 2, 0).numpy()

    image = (image * 255).clip(0, 255).astype("uint8")


    # H. Save generated image

    image_path = OUTPUT_DIR / "generated_floor_plan.png"

    Image.fromarray(image).save(image_path)

    print("\nFloor plan generated successfully!")

    print("JSON saved:", json_path)

    print("Image saved:", image_path)


# ==========================================
# 5. USER INPUT
# ==========================================

if __name__ == "__main__":

    description = input("\nDescribe your house: ")

    generate_floor_plan(description)
