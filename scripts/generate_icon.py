"""Generate a crisp multi-resolution EchoSight.ico app icon in assets/."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def build_icon() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Deep obsidian rounded badge with crisp cyan/blue rim
    draw.rounded_rectangle(
        [(10, 10), (size - 10, size - 10)],
        radius=54,
        fill=(11, 14, 20, 255),
        outline=(56, 189, 248, 255),
        width=8,
    )
    # Outer echo acoustic ring
    draw.arc([(40, 40), (size - 40, size - 40)], start=210, end=330, fill=(34, 197, 94, 255), width=10)
    draw.arc([(40, 40), (size - 40, size - 40)], start=30, end=150, fill=(59, 130, 246, 255), width=10)
    # Inner sight lens ring + emerald core
    draw.ellipse([(74, 74), (size - 74, size - 74)], outline=(226, 232, 240, 255), width=10)
    draw.ellipse([(108, 108), (size - 108, size - 108)], fill=(34, 197, 94, 255))

    png_path = ASSETS / "EchoSight.png"
    ico_path = ASSETS / "EchoSight.ico"
    img.save(png_path)
    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Generated {ico_path} and {png_path}")


if __name__ == "__main__":
    build_icon()
