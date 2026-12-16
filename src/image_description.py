# 1. Load your Groq API key.
# 2. Open one RPLAN image.
# 3. Convert it into Base64 format.
# 4. Send it to Groq's vision model.
# 5. Receive a floor-plan description.
# 6. Save the description as a .txt file.



import os
import base64
import mimetypes

from groq import Groq
from dotenv import load_dotenv

from config import IMAGE_DIR, DESCRIPTION_DIR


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
# 3. Convert image into Base64 format
# ==========================================

def encode_image(image_path):

    with open(image_path, "rb") as image_file:

        encoded_image = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return encoded_image


# ==========================================
# 4. Generate floor-plan description
# ==========================================

def describe_floor_plan(image_path):

    # Encode image
    base64_image = encode_image(image_path)

    # Detect image format
    mime_type, _ = mimetypes.guess_type(image_path)

    if mime_type is None or not mime_type.startswith("image/"):
        raise ValueError(f"Unsupported image format: {image_path}")

    # Create image URL
    image_url = f"data:{mime_type};base64,{base64_image}"

    # Professional architectural analysis prompt
    prompt = """
    You are an expert architectural floor-plan analysis system.

    Your task is to carefully analyze the provided residential
    floor-plan image and produce an accurate, structured description
    of its spatial layout.

    Analyze the image according to the following requirements:

    1. ROOM IDENTIFICATION
       - Identify every clearly recognizable room.
       - Classify rooms using appropriate categories, such as:
         living room, bedroom, kitchen, bathroom, dining room,
         corridor, balcony, storage room, and other spaces.
       - Do not assign a room category unless the visual evidence
         supports it.

    2. SPATIAL POSITION
       - Describe the approximate position of each room.
       - Use consistent image-relative directions:
         top, bottom, left, right, center, upper-left,
         upper-right, lower-left, and lower-right.
       - Describe the relative placement of rooms.

    3. ROOM DIMENSIONS AND PROPORTIONS
       - Report dimensions only when they are explicitly visible
         or can be reliably estimated from the image.
       - Otherwise, describe the room's relative size as
         small, medium, or large.
       - Never invent numerical measurements.

    4. ROOM ADJACENCY AND CONNECTIVITY
       - Identify which rooms share a boundary or are directly
         adjacent.
       - Describe visible connections between rooms.
       - Distinguish direct adjacency from proximity.
       - Do not assume two rooms are connected simply because
         they are close to each other.

    5. DOORS AND WINDOWS
       - Identify visible doors and windows.
       - Describe their approximate positions.
       - Mention which rooms they appear to connect or serve,
         when this can be determined.
       - Do not invent openings that are not visible.

    6. OVERALL LAYOUT
       - Describe the general organization of the floor plan.
       - Explain how the rooms are arranged in relation to
         one another.
       - Identify the main circulation areas, if visible.

    OUTPUT REQUIREMENTS:

    - Organize the description using the six sections above.
    - Use clear, precise architectural terminology.
    - Preserve spatial relationships between rooms.
    - Clearly distinguish observed information from uncertain
      interpretations.
    - If something cannot be identified, explicitly state
      "Not clearly identifiable".
    - Do not add assumptions or details that are unsupported
      by the image.

    Accuracy is more important than completeness.
    """

    # Send request to Groq
    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ],

        temperature=0.2,
        max_completion_tokens=800
    )

    # Extract generated description
    description = response.choices[0].message.content

    return description


# ==========================================
# 5. Main execution
# ==========================================

if __name__ == "__main__":

    # Select one sample image
    image_path = IMAGE_DIR / "0.png"

    # Generate description
    description = describe_floor_plan(str(image_path))

    # Display description
    print("\nGenerated Floor-Plan Description:\n")
    print(description)

    # Create output directory if needed
    DESCRIPTION_DIR.mkdir(parents=True, exist_ok=True)

    # Save description
    output_path = DESCRIPTION_DIR / "0.txt"

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(description)

    print("\nDescription saved successfully!")
    print("Saved at:", output_path)

