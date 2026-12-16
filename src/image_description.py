
import sys
import base64
import mimetypes
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from config import IMAGE_DIR, DESCRIPTION_DIR

# Load API key from .env
load_dotenv()

client = Groq()

MODEL_NAME = "qwen/qwen3.8-27b"

# Create output directory
DESCRIPTION_DIR.mkdir(parents=True, exist_ok=True)


def encode_image(image_path):
    """Convert an image into Base64 format."""

    with open(image_path, "rb") as file:
        image_data = base64.b64encode(file.read()).decode("utf-8")

    mime_type, _ = mimetypes.guess_type(image_path)

    return f"data:{mime_type};base64,{image_data}"


def describe_floor_plan(image_path):
    """Generate a textual description of a floor plan."""

    image_url = encode_image(image_path)

    prompt = """
    Analyze this residential floor-plan image.

    Describe:
    1. The rooms you can identify.
    2. Their approximate positions.
    3. Their approximate dimensions, if visible.
    4. Which rooms appear adjacent to each other.
    5. Visible doors and windows.

    Do not invent details that cannot be identified.
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url}
                    }
                ]
            }
        ],
        temperature=0.2,
        max_completion_tokens=800
    )

    return response.choices[0].message.content


# Get first 5 images in numerical order
image_files = sorted(
    IMAGE_DIR.glob("*.png"),
    key=lambda path: int(path.stem)
)[:5]

print("Images found:", len(image_files))

# Generate and save descriptions
for image_path in image_files:

    output_path = DESCRIPTION_DIR / f"{image_path.stem}.txt"

    # Skip descriptions that already exist
    if output_path.exists():
        print(f"Skipping {image_path.name}: description already exists")
        continue

    try:
        print(f"\nProcessing: {image_path.name}")

        description = describe_floor_plan(image_path)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(description)

        print(f"Description saved: {output_path.name}")

    except Exception as error:
        print(f"Error processing {image_path.name}: {error}")

print("\nDescription generation finished!")
