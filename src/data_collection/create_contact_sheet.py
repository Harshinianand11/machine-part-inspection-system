from pathlib import Path
from PIL import Image, ImageDraw
import math

frames_dir = Path("data/extracted/frames")

images = sorted(
    list(frames_dir.glob("*.jpg")) +
    list(frames_dir.glob("*.png"))
)

if not images:
    raise RuntimeError("No extracted frames found.")

# Thumbnail dimensions
thumb_width = 320
thumb_height = 220

columns = 4
rows = math.ceil(len(images) / columns)

sheet_width = columns * thumb_width
sheet_height = rows * thumb_height

sheet = Image.new(
    "RGB",
    (sheet_width, sheet_height),
    color="white"
)

draw = ImageDraw.Draw(sheet)

for index, image_path in enumerate(images):

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((thumb_width - 10, thumb_height - 40))

    x = (index % columns) * thumb_width
    y = (index // columns) * thumb_height

    # Center the image inside its thumbnail cell
    image_x = x + (thumb_width - image.width) // 2
    image_y = y + 5

    sheet.paste(image, (image_x, image_y))

    # Display filename below thumbnail
    draw.text(
        (x + 5, y + thumb_height - 30),
        image_path.name,
        fill="black"
    )

output_path = frames_dir / "contact_sheet.jpg"

sheet.save(output_path, quality=95)

print(f"Contact sheet generated: {output_path.resolve()}")
print(f"Total images: {len(images)}")
