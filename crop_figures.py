"""Crop vector figures from the original PDF; requires PyMuPDF."""
from pathlib import Path
import json
import fitz

ROOT = Path(__file__).resolve().parent
FIGURES = [
    (1, 3, (68, 54, 287, 225)),
    (2, 4, (310, 53, 565, 205)),
    (3, 5, (314, 55, 562, 239)),
    (4, 7, (50, 54, 300, 241)),
    (5, 8, (313, 54, 564, 327)),
    (6, 10, (58, 54, 291, 243)),
    (7, 10, (58, 273, 292, 459)),
    (8, 10, (320, 54, 555, 243)),
    (9, 10, (320, 273, 555, 458)),
    (10, 11, (57, 54, 292, 236)),
    (11, 11, (58, 264, 291, 449)),
]


def main():
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    source = fitz.open(ROOT / "rl-mac.pdf")
    manifest = []
    for number, page, box in FIGURES:
        crop = fitz.Rect(box)
        target = fitz.open()
        target.new_page(width=crop.width, height=crop.height).show_pdf_page(
            fitz.Rect(0, 0, crop.width, crop.height), source, page - 1, clip=crop
        )
        name = f"figure-{number:02d}.pdf"
        target.save(output / name, garbage=4, deflate=True)
        target.close()
        manifest.append({"figure": number, "source_page": page,
                         "crop_points": box, "file": name})
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
