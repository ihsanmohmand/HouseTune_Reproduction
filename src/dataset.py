
from collections import Counter
from PIL import Image, ImageDraw

from config import IMAGE_DIR, OUTPUT_DIR


# Find all image files
image_paths = [
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]
]

print("Total images:", len(image_paths))


# Analyze colors across five sample images

combined_colors = Counter()

for sample_path in image_paths[:5]:

    with Image.open(sample_path) as img:

        rgb_image = img.convert("RGB")

        colors = Counter(rgb_image.get_flattened_data())

        combined_colors.update(colors)

        print("Processed:", sample_path.name)


# Display combined color frequencies

print("\nMost common colors across all five images:")

for color, count in combined_colors.most_common(20):
    print(color, ":", count)


# Create a combined visual color palette

palette = Image.new("RGB", (600, 550), "white")
draw = ImageDraw.Draw(palette)

for i, (color, count) in enumerate(combined_colors.most_common(15)):

    y = 10 + i * 35

    draw.rectangle(
        (10, y, 70, y + 25),
        fill=color
    )

    draw.text(
        (85, y + 5),
        f"RGB: {color} | Pixels: {count}",
        fill="black"
    )

palette.save(OUTPUT_DIR / "color_palette.png")

print("\nCombined color palette saved successfully!")


# Check dimensions of all images

dimension_counts = Counter()

for i, path in enumerate(image_paths, start=1):

    with Image.open(path) as img:
        dimension_counts[img.size] += 1

    if i % 500 == 0:
        print(f"Processed {i}/{len(image_paths)} images")

print("\nImage dimension distribution:")

for dimensions, count in dimension_counts.most_common():
    print(dimensions, ":", count)

# Inspect image channels

sample_path = image_paths[0]

with Image.open(sample_path) as img:

    print("\nChannel inspection:")
    print("Image mode:", img.mode)
    print("Number of bands:", len(img.getbands()))
    print("Bands:", img.getbands())