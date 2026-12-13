"""Tests for eval/add_phone_photos.py: GPS and other EXIF go, the rotation stays, the picture is unchanged."""

import io

import pytest
from PIL import Image, ImageChops, ImageDraw

from eval import add_phone_photos as photos

GPS = {1: "N", 2: (37.0, 58.0, 12.5), 3: "E", 4: (23.0, 43.0, 1.0)}  # Athens


def phone_jpeg(orientation=6, gps=True, model="Phone X", fmt="JPEG"):
    image = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(image).text((20, 100), "ΣΜΥΡΝΗΣ 22  1-07214837-09", fill="black")
    exif = Image.Exif()
    if orientation:
        exif[photos.ORIENTATION] = orientation
    exif[0x0110] = model  # phone model
    exif[0x0132] = "2026:12:13 21:30:00"  # date and time
    if gps:
        exif[photos.GPS_IFD] = GPS
    output = io.BytesIO()
    image.save(output, fmt, exif=exif.tobytes(), quality=90)
    return output.getvalue()


@pytest.fixture
def folders(tmp_path):
    source, cases = tmp_path / "from_phone", tmp_path / "cases"
    source.mkdir()
    return source, cases


def test_gps_and_other_exif_go_and_the_rotation_stays(folders):
    source, cases = folders
    (source / "logariasmos_2__phone_sideways.jpg").write_bytes(phone_jpeg(orientation=6))

    assert photos.add_photos(source, cases) == [("logariasmos_2__phone_sideways.jpg", 6)]
    with Image.open(cases / "logariasmos_2__phone_sideways.jpg") as copy:
        exif = copy.getexif()
        assert dict(exif) == {photos.ORIENTATION: 6}
        assert exif.get_ifd(photos.GPS_IFD) == {}


def test_the_picture_is_not_compressed_again(folders):
    source, cases = folders
    original = phone_jpeg()
    (source / "logariasmos_1__phone_clean.jpg").write_bytes(original)
    photos.add_photos(source, cases)
    with Image.open(io.BytesIO(original)) as before, Image.open(cases / "logariasmos_1__phone_clean.jpg") as after:
        assert after.size == before.size
        difference = ImageChops.difference(before.convert("RGB"), after.convert("RGB"))
        assert max(high for _, high in difference.getextrema()) <= 8  # same JPEG tables: at most rounding


def test_large_photo_is_shrunk_to_2400_and_the_rotation_tag_stays(folders):
    source, cases = folders
    exif = Image.Exif()
    exif[photos.ORIENTATION] = 6
    exif[photos.GPS_IFD] = GPS
    Image.new("RGB", (4032, 3024), "white").save(
        source / "logariasmos_2__phone_angle.jpg", "JPEG", exif=exif.tobytes()
    )

    photos.add_photos(source, cases)
    with Image.open(cases / "logariasmos_2__phone_angle.jpg") as copy:
        assert copy.size == (2400, 1800)  # still landscape: the pixels are not turned
        assert dict(copy.getexif()) == {photos.ORIENTATION: 6}


def test_photo_without_rotation_gets_no_exif_at_all(folders):
    source, cases = folders
    (source / "logariasmos_3__phone_angle.jpg").write_bytes(phone_jpeg(orientation=None))
    assert photos.add_photos(source, cases) == [("logariasmos_3__phone_angle.jpg", None)]
    with Image.open(cases / "logariasmos_3__phone_angle.jpg") as copy:
        assert dict(copy.getexif()) == {}


def test_name_case_and_jpeg_ending_are_normalised(folders):
    source, cases = folders
    (source / "Logariasmos_1__PHONE_LIGHT.JPEG").write_bytes(phone_jpeg())
    assert photos.add_photos(source, cases)[0][0] == "logariasmos_1__phone_light.jpg"


def phone_mpo():
    """Like many phones: the photo plus a second picture inside the same file, with GPS."""
    main = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(main).text((20, 100), "1-07214837-09", fill="black")
    exif = Image.Exif()
    exif[photos.ORIENTATION] = 6
    exif[photos.GPS_IFD] = GPS
    output = io.BytesIO()
    main.save(output, "MPO", save_all=True, append_images=[Image.new("RGB", (160, 120), "grey")],
              exif=exif.tobytes(), quality=90)
    return output.getvalue()


def test_mpo_keeps_only_the_main_picture_without_gps(folders):
    source, cases = folders
    original = phone_mpo()
    with Image.open(io.BytesIO(original)) as image:
        assert image.format == "MPO" and image.n_frames == 2  # the test file is what we think
    (source / "logariasmos_2__phone_clean.jpg").write_bytes(original)

    assert photos.add_photos(source, cases) == [("logariasmos_2__phone_clean.jpg", 6)]
    with Image.open(cases / "logariasmos_2__phone_clean.jpg") as copy:
        assert copy.format == "JPEG" and copy.size == (320, 240)
        assert dict(copy.getexif()) == {photos.ORIENTATION: 6}


def test_doubled_jpeg_ending_is_accepted(folders):
    source, cases = folders
    (source / "logariasmos_1__phone_clean.jpg.jpeg").write_bytes(phone_jpeg())
    assert photos.add_photos(source, cases)[0][0] == "logariasmos_1__phone_clean.jpg"


@pytest.mark.parametrize("name, message", [
    ("IMG_2041.jpg", "name it"),
    ("logariasmos_2__phone_crumpled.jpg", "name it"),  # not one of the 4 conditions
    ("logariasmos_4__phone_clean.jpg", "name it"),
    ("logariasmos_1__phone_clean.heic", "HEIC"),
])
def test_wrong_names_are_refused_and_nothing_is_copied(folders, name, message):
    source, cases = folders
    (source / "logariasmos_1__phone_clean.jpg").write_bytes(phone_jpeg())
    (source / name).write_bytes(phone_jpeg())
    with pytest.raises(photos.PhotoError, match=message):
        photos.add_photos(source, cases)
    assert not cases.exists()  # checked before anything is written


def test_png_named_jpg_is_refused(folders):
    source, cases = folders
    (source / "logariasmos_1__phone_clean.jpg").write_bytes(phone_jpeg(fmt="PNG"))
    with pytest.raises(photos.PhotoError, match="not a JPEG"):
        photos.add_photos(source, cases)


def test_existing_photo_is_kept_unless_replace(folders):
    source, cases = folders
    (source / "logariasmos_1__phone_clean.jpg").write_bytes(phone_jpeg())
    photos.add_photos(source, cases)
    with pytest.raises(photos.PhotoError, match="--replace"):
        photos.add_photos(source, cases)
    assert photos.add_photos(source, cases, replace=True)


def test_two_files_for_the_same_case_are_refused(folders):
    source, cases = folders
    (source / "logariasmos_1__phone_clean.jpg").write_bytes(phone_jpeg())
    (source / "logariasmos_1__phone_clean.jpeg").write_bytes(phone_jpeg())
    with pytest.raises(photos.PhotoError, match="same case"):
        photos.add_photos(source, cases)
