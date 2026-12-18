
import json
import sys
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv

# Add project root to Python import path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from config import DESCRIPTION_DIR, LAYOUT_DIR

# Load API key
load_dotenv()

client = Groq()

MODEL_NAME = "qwen/qwen3.8-27b"

# Create output directory
LAYOUT_DIR.mkdir(parents=True, exist_ok=True)


def description_to_json(description):
    """Convert a floor-plan description into structured JSON."""

    prompt = f"""
    Convert the following residential floor-plan description
    into structured JSON.

    Description:
    {description}

    Follow this exact structure:

    {{
        "rooms": [
            {{
                "id": 1,
                "name": "Living Room",
                "position": {{
                    "x": 25,
                    "y": 30
                }},
                "dimensions": {{
                    "width": 30,
                    "height": 25
                }},
                "adjacent_to": [],
                "doors": [],
                "windows": []
            }}
        ]
    }}

    Rules:
    1. Use numerical values from 0 to 100.
    2. x and y represent the room center.
    3. (0,0) is the top-left corner.
    4. Width and height represent room dimensions.
    5. Use unique room IDs.
    6. Do not invent information.
    7. Return valid JSON only.
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_completion_tokens=800,
        response_format={"type": "json_object"}
    )

    return response.choices[0].message.content


# Run batch processing only when this file is executed directly
if __name__ == "__main__":

    # Find all descriptions
    description_files = sorted(
        DESCRIPTION_DIR.glob("*.txt"),
        key=lambda path: int(path.stem)
    )

    print("Descriptions found:", len(description_files))

    # Convert each description into JSON
    for description_path in description_files:

        output_path = LAYOUT_DIR / f"{description_path.stem}.json"

        # Skip existing JSON files
        if output_path.exists():
            print(f"Skipping {description_path.name}: JSON already exists")
            continue

        try:
            print(f"\nProcessing: {description_path.name}")

            # Read description
            with open(description_path, "r", encoding="utf-8") as file:
                description = file.read()

            # Generate JSON
            result = description_to_json(description)

            # Validate JSON syntax
            layout_data = json.loads(result)

            # Save JSON
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(layout_data, file, indent=4)

            print(f"JSON saved: {output_path.name}")

        except Exception as error:
            print(f"Error processing {description_path.name}: {error}")

    print("\nJSON generation finished!")
