"""The ImgEdit pack tool, on made-up files. Nothing is downloaded."""
import io
import json
import tarfile

import pytest

pytest.importorskip("cv2")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from tools import make_imgedit_pack as tool  # noqa: E402
from tools.make_product_masks import hinted_outline, main as draw_masks  # noqa: E402
from twisttest.image.items import load_pack  # noqa: E402

REQUEST = "Change the  background to a “snowy” field ."  # odd on purpose: kept word for word


@pytest.fixture
def raw(tmp_path):
    """A small copy of the benchmark's layout, with one row per pick and one of another type."""
    folder = tmp_path / "raw" / "Benchmark" / "singleturn"
    (folder / "daily object").mkdir(parents=True)
    rows = {}
    for key, *_ in tool.PICKS:
        rows[key] = {"id": f"daily object/{key}.jpg", "prompt": f"{REQUEST} {key}", "edit_type": "background"}
        photo = np.full((80, 80, 3), 235, np.uint8)
        photo[20:60, 25:55] = (200, 30, 30)
        Image.fromarray(photo).save(folder / rows[key]["id"])
    rows["1"] = {"id": "daily object/290.jpg", "prompt": "Remove it.", "edit_type": "remove"}
    (folder / "singleturn.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path / "raw"


def test_the_pack_has_the_picks_in_order_with_the_requests_word_for_word(raw, tmp_path):
    path = tool.write(raw, tmp_path / "pack")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["request"] for row in rows] == [f"{REQUEST} {key}" for key, *_ in tool.PICKS]
    assert [row["product_id"] for row in rows] == [
        "baby-onesie", "rain-boot", "tiny-house", "sports-car", "blue-bird", "motorcycle"]
    assert all(row["label_text"] == "" for row in rows)
    assert all(len(row["asks"]) == 1 and row["asks"][0].endswith("?") for row in rows)
    source = raw / "Benchmark" / "singleturn" / "daily object" / "290.jpg"
    assert (path.parent / rows[0]["photo"]).read_bytes() == source.read_bytes()


def test_the_pack_loads_and_five_photos_leave_out_the_spare(raw, tmp_path):
    pack = tmp_path / "pack"
    path = tool.write(raw, pack)
    draw_masks(["--photos", str(pack / "photos"), "--masks", str(pack / "masks"),
                "--previews", str(tmp_path / "previews")])
    assert len(load_pack(path)) == 6
    assert "motorcycle" not in [item.product_id for item in load_pack(path, max_products=5)]


@pytest.mark.parametrize("key, change", [
    ("1", {}), ("missing", {}), ("290", {"id": "../../outside.jpg"}), ("290", {"id": "daily object/none.jpg"})])
def test_a_wrong_pick_stops_before_anything_is_written(raw, tmp_path, key, change):
    (raw / "outside.jpg").write_bytes(b"x")
    path = raw / "Benchmark" / "singleturn" / "singleturn.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows["290"].update(change)
    path.write_text(json.dumps(rows), encoding="utf-8")
    picks = (tool.PICKS[1], (key, "thing", "thing", "Is it?"))
    with pytest.raises(SystemExit):
        tool.write(raw, tmp_path / "pack", picks)
    assert not (tmp_path / "pack").exists()


@pytest.mark.parametrize("name, kind", [
    ("../evil.txt", tarfile.REGTYPE), ("/evil.txt", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)])
def test_an_archive_cannot_write_outside_its_folder(tmp_path, name, kind):
    with tarfile.open(tmp_path / "a.tar", "w") as tar:
        member = tarfile.TarInfo(name)
        member.type, member.linkname = kind, "../x"
        member.size = 2 if kind == tarfile.REGTYPE else 0
        tar.addfile(member, io.BytesIO(b"hi"))
    target = tmp_path / "in" / "raw"
    try:
        tool.extract(tmp_path / "a.tar", target)
    except (SystemExit, tarfile.TarError):
        pass
    written = [path for path in tmp_path.rglob("*") if path.is_file() and path.name != "a.tar"]
    assert all(path.is_relative_to(target) for path in written)


def test_a_traced_outline_finds_the_true_edge_and_leaves_out_gaps():
    photo = np.full((120, 120, 3), 235, np.uint8)
    photo[30:90, 30:90] = (200, 30, 30)
    photo[50:70, 50:70] = 235
    rough = [[[27, 28], [93, 27], [92, 93], [28, 92]]]
    mask = hinted_outline(photo, rough, [[[50, 50], [69, 50], [69, 69], [50, 69]]])
    wanted = (photo[..., 1] == 30)
    assert (mask != wanted).mean() < 0.005
    assert not mask[50:70, 50:70].any()
