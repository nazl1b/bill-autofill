"""Make synthetic pictures of the 3 sample PDFs: the photo conditions we can reproduce exactly.

    python -m eval.make_photo_cases                       # 5 conditions x 3 bills -> eval/cases/
    python -m eval.make_photo_cases --clean --out eval/pilot   # clean 200 dpi pages only (model choice test)

Each PDF page is drawn at 200 dpi (about what a phone photo of an A4 page gives after
the app shrinks it), then changed with fixed settings, so every run gives the same files:

    synth_tilt        turned ~6 degrees, with perspective, on a grey table
    synth_blur        out of focus, at the edge of what a person still reads
    synth_dim         dark, yellow light, a shadow across the page
    synth_lowres      ~70 dpi and heavy JPEG compression (an old phone, a forwarded image)
    synth_two_pages   pages 1 and 2 as two pictures of one bill

Only page 1 is used for the single pictures: the five fields are there on all three bills.
Real phone photos of the screen (reflections, moire, sideways) come from eval/add_phone_photos.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "eval" / "cases"
BILLS = ("logariasmos_1", "logariasmos_2", "logariasmos_3")
DPI = 200
TABLE_GREY = (128, 126, 120)


def render_page(pdf_path: Path, index: int = 0, dpi: int = DPI) -> Image.Image:
    """One PDF page as an RGB picture at this resolution."""
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        page = document[index]
        image = page.render(scale=dpi / 72).to_pil().convert("RGB")
        page.close()
        return image
    finally:
        document.close()


def tilt(page: Image.Image) -> Image.Image:
    """On a table, the camera a little off to one side: perspective, then ~6 degrees."""
    w, h = page.size
    margin = int(w * 0.08)
    table = Image.new("RGB", (w + 2 * margin, h + 2 * margin), TABLE_GREY)
    table.paste(page, (margin, margin))
    tw, th = table.size
    squeeze = int(tw * 0.06)  # the far (top) edge looks narrower
    # QUAD: the source corners (upper-left, lower-left, lower-right, upper-right) fill the output.
    quad = (-squeeze, 0, 0, th, tw, th, tw + squeeze, 0)
    table = table.transform((tw, th), Image.Transform.QUAD, quad, Image.Resampling.BICUBIC, fillcolor=TABLE_GREY)
    return table.rotate(6, Image.Resampling.BICUBIC, expand=True, fillcolor=TABLE_GREY)


def blur(page: Image.Image) -> Image.Image:
    return page.filter(ImageFilter.GaussianBlur(radius=1.8))


def dim(page: Image.Image) -> Image.Image:
    """Evening lamp: darker, yellow, and the shadow of a hand across the lower right."""
    darker = ImageEnhance.Brightness(page).enhance(0.62)
    r, g, b = darker.split()
    yellow = Image.merge("RGB", (r, g.point(lambda v: int(v * 0.93)), b.point(lambda v: int(v * 0.70))))
    w, h = yellow.size
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).polygon([(int(w * 0.55), h), (w, int(h * 0.45)), (w, h)], fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=w // 25))
    return Image.composite(Image.new("RGB", (w, h), (20, 18, 10)), yellow, shadow)


def lowres(page: Image.Image) -> Image.Image:
    w, h = page.size
    return page.resize((int(w * 0.35), int(h * 0.35)), Image.Resampling.LANCZOS)


SINGLE = {"synth_tilt": tilt, "synth_blur": blur, "synth_dim": dim, "synth_lowres": lowres}
JPEG_QUALITY = {"synth_lowres": 55}  # the others: 85, like a phone


def make_cases(pdf_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for bill in BILLS:
        pdf = pdf_dir / f"{bill}.pdf"
        page1 = render_page(pdf, 0)
        for condition, change in SINGLE.items():
            path = out_dir / f"{bill}__{condition}.jpg"
            change(page1).save(path, "JPEG", quality=JPEG_QUALITY.get(condition, 85))
            written.append(path)
        folder = out_dir / f"{bill}__synth_two_pages"
        folder.mkdir(exist_ok=True)
        for number, index in ((1, 0), (2, 1)):
            path = folder / f"p{number}.jpg"
            (page1 if index == 0 else render_page(pdf, index)).save(path, "JPEG", quality=85)
            written.append(path)
    return written


def make_clean(pdf_dir: Path, out_dir: Path) -> list[Path]:
    """Page 1 of each bill, clean, as PNG: the same picture for every model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for bill in BILLS:
        path = out_dir / f"{bill}__synth_clean.png"
        render_page(pdf_dir / f"{bill}.pdf", 0).save(path, "PNG")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make synthetic pictures of the sample PDFs.")
    parser.add_argument("--pdf-dir", type=Path, default=CASES_DIR, help="Where logariasmos_N.pdf are.")
    parser.add_argument("--out", type=Path, default=CASES_DIR)
    parser.add_argument("--clean", action="store_true", help="Only clean page-1 pictures (for the model choice test).")
    args = parser.parse_args(argv)
    written = (make_clean if args.clean else make_cases)(args.pdf_dir, args.out)
    for path in written:
        print(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}  {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
