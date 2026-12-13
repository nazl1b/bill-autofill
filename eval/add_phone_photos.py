"""Copy phone photos into eval/cases/, shrunk, keeping only the rotation from their EXIF.

    python -m eval.add_phone_photos "C:\\path\\to\\photos"
    python -m eval.add_phone_photos "C:\\path\\to\\photos" --replace     # overwrite photos already added

A phone photo carries more than the picture: GPS position, phone model, date and time.
None of that belongs in the repository. The rotation (EXIF Orientation) stays: the app
needs it to turn the picture upright.

Names (case does not matter), 4 per bill, photos of the bill on the computer screen:
    logariasmos_N__phone_clean.jpg     straight, the whole page
    logariasmos_N__phone_angle.jpg     at ~30-40 degrees
    logariasmos_N__phone_light.jpg     reflection on the screen or a lamp
    logariasmos_N__phone_sideways.jpg  phone held sideways (the page in a landscape frame)
with N = 1, 2 or 3. JPEG only: on an iPhone, Settings > Camera > Formats > Most Compatible.
A doubled ending (".jpg.jpeg", which Windows hides) is accepted.

A photo whose long side is over 2400 pixels is shrunk to 2400, the size the app itself
shrinks to before the model sees it (app/files.py), and saved at quality 90: the same
pictures for the measurement, a third of the size in git. The pixels are not turned;
the rotation tag stays, so the app still has to turn the picture.

Many phones write MPO: a JPEG with extra pictures inside (depth, brightness map). Only
the main picture is copied. A photo that needs no shrinking is saved with the original's
own JPEG tables, so its quality stays as it was.
After copying, the file is read back to check that no GPS and no other EXIF is left.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # so "python eval/add_phone_photos.py" works too
    sys.path.insert(0, str(ROOT))

from app.files import IMAGE_MAX_SIDE  # noqa: E402

CASES_DIR = ROOT / "eval" / "cases"

NAME = re.compile(r"^(logariasmos_[123]__phone_(?:clean|angle|light|sideways))(?:\.jpe?g){1,2}$", re.IGNORECASE)
SHRUNK_QUALITY = 90
ORIENTATION = 0x0112
GPS_IFD = 0x8825
ROTATION = {1: "όρθια", 3: "ανάποδα (180°)", 6: "στο πλάι (90°)", 8: "στο πλάι (270°)"}


class PhotoError(ValueError):
    """A file that cannot be added as it is; the message says what to do."""


def target_name(source: Path) -> str:
    match = NAME.match(source.name)
    if not match:
        if source.suffix.lower() in {".heic", ".heif"}:
            raise PhotoError(f"{source.name}: HEIC. Set the camera to JPEG (iPhone: Most Compatible) or export as JPEG.")
        raise PhotoError(
            f"{source.name}: name it logariasmos_N__phone_<clean|angle|light|sideways>.jpg (N = 1, 2 or 3)."
        )
    return match.group(1).lower() + ".jpg"


def clean_copy(source: Path, target: Path) -> int | None:
    """Write a copy whose EXIF holds only the rotation. Returns the rotation value (or None)."""
    with Image.open(source) as image:
        if image.format not in {"JPEG", "MPO"}:  # MPO: a JPEG with extra frames, from some phones
            raise PhotoError(f"{source.name}: not a JPEG inside ({image.format}).")
        orientation = image.getexif().get(ORIENTATION)
        exif = Image.Exif()
        if orientation:
            exif[ORIENTATION] = orientation
        # comment=b"": Pillow would otherwise copy a comment from the original.
        options = {"exif": exif.tobytes(), "comment": b""}
        if image.info.get("icc_profile"):  # colours, nothing personal
            options["icc_profile"] = image.info["icc_profile"]
        if max(image.size) > IMAGE_MAX_SIDE:
            image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))  # keeps proportions, does not turn
            options["quality"] = SHRUNK_QUALITY
        else:
            # The original's own tables ("quality=keep" works only for plain JPEG, not MPO).
            options["qtables"] = image.quantization
            options["subsampling"] = JpegImagePlugin.get_sampling(image)
        image.save(target, "JPEG", **options)
    check(target, orientation)
    return orientation


def check(path: Path, orientation: int | None) -> None:
    """Read the copy back: rotation as before, nothing else."""
    with Image.open(path) as image:
        exif = image.getexif()
        left = {tag for tag in exif if tag != ORIENTATION}
        extra = image.format != "JPEG" or "xmp" in image.info or "comment" in image.info  # MPO: more pictures
        if exif.get_ifd(GPS_IFD) or left or extra or exif.get(ORIENTATION) != orientation:
            path.unlink()
            raise PhotoError(f"{path.name}: the copy still had metadata; it was deleted. Nothing was added.")


def add_photos(source_dir: Path, cases_dir: Path = CASES_DIR, replace: bool = False) -> list[tuple[str, int | None]]:
    """Check every file first, then copy: a bad name stops the whole batch before anything is written."""
    sources = sorted(p for p in source_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not sources:
        raise PhotoError(f"No files in {source_dir}.")
    plan = [(source, cases_dir / target_name(source)) for source in sources]
    names = [target.name for _, target in plan]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise PhotoError(f"Two files for the same case: {', '.join(duplicates)}.")
    if not replace:
        existing = [target.name for _, target in plan if target.exists()]
        if existing:
            raise PhotoError(f"Already in eval/cases/: {', '.join(existing)}. Use --replace to overwrite.")
    cases_dir.mkdir(parents=True, exist_ok=True)
    return [(target.name, clean_copy(source, target)) for source, target in plan]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Copy phone photos into eval/cases/ without GPS or other EXIF.")
    parser.add_argument("source", type=Path, help="Folder with the photos.")
    parser.add_argument("--cases-dir", type=Path, default=CASES_DIR)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)
    try:
        added = add_photos(args.source, args.cases_dir, args.replace)
    except PhotoError as error:
        sys.exit(str(error))
    for name, orientation in added:
        print(f"{name:<40} περιστροφή: {ROTATION.get(orientation, orientation or 'καμία')}, χωρίς GPS")
    print(f"{len(added)} φωτογραφίες στο {args.cases_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
