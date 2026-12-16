

from collections import Counter
from PIL import Image

from config import IMAGE_DIR


# Find all image files
image_paths = [
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]
]

print("Total images:", len(image_paths))

# Inspect the first image
if image_paths:

    sample_path = image_paths[0]

    with Image.open(sample_path) as img:

        print("Filename:", sample_path.name)
        print("Dimensions:", img.size)
        print("Image mode:", img.mode)

        rgb_image = img.convert("RGB")
        colors = Counter(rgb_image.getdata())

        print("\nMost common colors:")
        for color, count in colors.most_common(15):
            print(color, ":", count)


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
