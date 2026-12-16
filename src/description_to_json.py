
import sys
from pathlib import Path

# Add project root to Python search path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os
import json

from groq import Groq
from dotenv import load_dotenv

from config import DESCRIPTION_DIR, LAYOUT_DIR


# ==========================================
# 1. Load environment variables
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# ==========================================
# 2. Initialize Groq client
# ==========================================

client = Groq(api_key=api_key)

MODEL_NAME = "qwen/qwen3.8-27b"


# ==========================================
# 3. Read floor-plan description
# ==========================================

def load_description(description_path):

    with open(description_path, "r", encoding="utf-8") as file:
        description = file.read()

    return description


# ==========================================
# 4. Convert description into JSON
# ==========================================

def description_to_json(description):

    prompt = f"""
You are an expert architectural floor-plan layout
structuring system.

Convert the given floor-plan description into
structured JSON.

RULES:

1. ROOM IDENTIFICATION
- Extract every room explicitly mentioned.
- Give each room a unique integer ID starting from 1.
- Preserve the room names.
- Do not invent additional rooms.

2. ROOM POSITION
- Represent each room using numerical center coordinates.
- Use x for horizontal position.
- Use y for vertical position.
- Use a normalized coordinate system from 0 to 100.
- (0, 0) represents the top-left of the floor plan.
- (100, 100) represents the bottom-right.
- Estimate coordinates using the description.
- If position is unknown, use null.

3. ROOM DIMENSIONS
- Represent room dimensions using width and height.
- Use normalized values from 0 to 100.
- Width represents horizontal size.
- Height represents vertical size.
- Estimate dimensions only when the description
  provides enough information.
- Otherwise use null.

4. ROOM ADJACENCY
- Record direct adjacencies only.
- Use room IDs.
- Do not include the room itself.
- Do not invent adjacency relationships.

5. DOORS AND WINDOWS
- Extract only explicitly mentioned doors and windows.
- Use empty arrays if information is unavailable.

6. UNCERTAINTY
- Do not invent measurements or positions.
- Use null when information cannot be estimated reliably.
- Remember that all numerical estimates are approximate.

OUTPUT FORMAT:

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
            "adjacent_to": [2, 3],
            "doors": [],
            "windows": []
        }}
    ]
}}

OUTPUT REQUIREMENTS:

- Return valid JSON only.
- Do not use Markdown code fences.
- Do not include explanations.
- Follow the exact schema.
- Use null for unknown numerical values.
- Make sure every opening and closing bracket is present.
- Make sure every JSON object is properly closed.

FLOOR-PLAN DESCRIPTION:

{description}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=800
    )

    result = response.choices[0].message.content

    return result


# ==========================================
# 5. Main execution
# ==========================================

if __name__ == "__main__":

    description_path = DESCRIPTION_DIR / "0.txt"

    description = load_description(description_path)

    result = description_to_json(description)

    print("\nRaw response from Groq:\n")
    print(result)

    print("\nResponse length:", len(result))

    try:

        layout = json.loads(result)

    except json.JSONDecodeError as error:

        print("\nJSON parsing failed!")
        print("Error:", error)

        raise

    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = LAYOUT_DIR / "0.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(layout, file, indent=4)

    print("\nJSON generated successfully!")
    print("Saved at:", output_path)
