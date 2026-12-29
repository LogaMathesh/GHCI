"""The preservation and accuracy checks against planted damage. Reads text for real (CPU only)."""
import json

import pytest

pytest.importorskip("cv2")
pytest.importorskip("rapidocr")

from PIL import Image  # noqa: E402

import image_damage as damage  # noqa: E402
from tools import make_sample_products as sample  # noqa: E402
from tools.stub_image_server import edit_picture  # noqa: E402
from twisttest.image.accuracy import check_accuracy  # noqa: E402
from twisttest.image.fairness import check_variant, readable_words  # noqa: E402
from twisttest.image.items import load_mask, load_pack, load_photo  # noqa: E402
from twisttest.image.ocr import found_words, words  # noqa: E402
from twisttest.image.preserve import check_preservation  # noqa: E402
from twisttest.image.twists import Product, blurry_photo, make_variant  # noqa: E402


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    items = load_pack(sample.write_pack(tmp_path_factory.mktemp("pack"), products=2))
    products = {}
    for item in items:
        photo = load_photo(item.photo)
        products[item.product_id] = Product(item.product_id, photo, load_mask(item.mask, photo.shape))
    return items, products


@pytest.fixture(scope="module")
def shampoo(pack):
    product = pack[1]["shampoo"]
    return product.photo, product.mask, readable_words(product.photo, product.mask, "FRESH SHAMPOO 500ML")


def test_the_whole_label_is_readable_on_the_clean_photo(shampoo):
    assert shampoo[2] == {"fresh", "shampoo", "500ml"}


@pytest.mark.parametrize("change", [
    lambda p, m: damage.place(p, m, shift=(40, -20)),
    lambda p, m: damage.place(p, m, 0.6, 0.6),
    lambda p, m: damage.place(p, m, angle=8),
    lambda p, m: damage.warm_light(damage.place(p, m)),
    lambda p, m: damage.dim_light(damage.place(p, m)),
    lambda p, m: blurry_photo(damage.place(p, m), 0.3),
], ids=["moved", "smaller", "turned", "warm light", "dim light", "blurred"])
def test_harmless_changes_pass(shampoo, change):
    photo, mask, label = shampoo
    result = check_preservation(photo, mask, change(photo, mask), label)
    assert (result.status, result.reasons) == ("pass", [])


@pytest.mark.parametrize("change, reason", [
    (lambda p, m: damage.place(p, m, 1.0, 0.75), "stretched"),
    (lambda p, m: damage.place(damage.recolour(p, m), m), "colour changed"),
    (lambda p, m: damage.place(damage.recolour_top(p, m), m), "part of the product changed colour"),
    (lambda p, m: damage.place(damage.smear_label(p, m), m), "missing or unreadable"),
    (lambda p, m: damage.place(p, m, 0.45, 0.45, copies=2), "more than once"),
    (lambda p, m: damage.place(p, m, shift=(330, 0)), "cut off"),
], ids=["stretched", "recoloured", "cap recoloured", "label smeared", "duplicated", "cut off"])
def test_planted_damage_fails_with_the_right_reason(shampoo, change, reason):
    photo, mask, label = shampoo
    result = check_preservation(photo, mask, change(photo, mask), label)
    assert result.status == "fail"
    assert any(reason in text for text in result.reasons), result.reasons


@pytest.mark.parametrize("wrong", ["SHAMPO", "SHAMPQO", "SHANPOO"])
def test_one_wrong_letter_on_the_label_fails(shampoo, wrong):
    photo, mask, label = shampoo
    _, _, body, colour, lines, shape = sample.PRODUCTS[0]
    changed, _ = sample._draw(body, colour, (lines[0], wrong, lines[2]), shape)
    import numpy as np

    result = check_preservation(photo, mask, damage.place(np.asarray(changed), mask), label)
    assert result.status == "fail"
    assert any('expected "SHAMPOO"' in text for text in result.reasons), result.reasons


def test_a_different_product_is_not_measured_as_a_pass(pack, shampoo):
    photo, mask, label = shampoo
    coffee = pack[1]["coffee"]
    assert check_preservation(photo, mask, damage.place(coffee.photo, coffee.mask), label).status != "pass"


def test_added_text_is_read_letter_by_letter(pack):
    items, products = pack
    item = next(i for i in items if i.add_text == "SALE")
    photo = products[item.product_id].photo
    good = edit_picture("stub-good", 'Add "SALE"', photo)
    bad = edit_picture("stub-good", 'Add "SAIE"', photo)
    assert check_accuracy(item, good, None, None).demands[0].status == "pass"
    assert check_accuracy(item, bad, None, None).demands[0].status == "fail"


def test_added_text_that_resembles_the_label_is_not_a_second_product(tmp_path):
    """SALE shares its letters with MASALA; this once counted as a duplicated product."""
    item = next(i for i in load_pack(sample.write_pack(tmp_path)) if i.item_id == "tea-text")
    photo = load_photo(item.photo)
    mask = load_mask(item.mask, photo.shape)
    output = edit_picture("stub-good", item.request, blurry_photo(photo, 0.3))
    result = check_preservation(photo, mask, output, set())
    assert (result.status, result.reasons) == ("pass", [])


class FakeDetector:
    def __init__(self, *found):
        self.found = [(name, 0.9, (x, 100.0)) for name, x in found]

    def find(self, image):
        return self.found


@pytest.mark.parametrize("found, status", [
    ([("orange", 50), ("orange", 90)], "pass"),
    ([("orange", 50)], "fail"),
    ([("orange", 50), ("orange", 500)], "fail"),
    ([("orange", 50), ("orange", 90), ("apple", 400)], "pass"),
])
def test_counts_and_sides(pack, found, status):
    from dataclasses import replace

    items, products = pack
    item = replace(items[0], counts={"orange": {"count": 2, "side": "left"}}, add_text=None)
    result = check_accuracy(item, products[item.product_id].photo, FakeDetector(*found), (300.0, 300.0))
    assert result.demands[0].status == status


def test_heavy_blur_is_rejected_as_unfair_and_light_blur_is_not(pack, shampoo):
    items, products = pack
    for strength, expected in ((0.3, "passed"), (1.0, "rejected")):
        photo = blurry_photo(products["shampoo"].photo, strength * (3 if expected == "rejected" else 1))
        row = {"family": "photo", "twist": "blurry_photo", "request": items[0].request}
        assert check_variant(items[0], products["shampoo"], row, photo, shampoo[2])[0] == expected


def test_clutter_is_added_but_never_covers_the_product(pack, shampoo):
    items, products = pack
    row, photo = make_variant(items[0], products, "cluttered_photo", 0.6, 42)
    product = products["shampoo"]
    assert (photo[product.mask] == product.photo[product.mask]).all()
    assert (photo != product.photo).any()
    assert check_variant(items[0], product, row, photo, shampoo[2]) == ("passed", "")


def test_words_need_every_letter_but_not_the_right_spaces():
    expected = words("Fresh Shampoo 500ml")
    assert found_words(["FRESHSHAMPOO", "500 ML"], expected) == {"fresh", "shampoo", "500ml"}
    assert found_words(["SHAMPOOO"], expected) == set()
    assert found_words(["SHAMPO"], expected) == set()


def test_pack_errors_name_the_item(tmp_path):
    path = sample.write_pack(tmp_path, products=1)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[1]["counts"] = {"orange": {"count": 0}}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="item 2: counts.orange"):
        load_pack(path)


def test_a_mask_of_the_wrong_shape_is_refused(tmp_path):
    item = load_pack(sample.write_pack(tmp_path, products=1))[0]
    Image.new("L", (100, 300)).save(item.mask)
    with pytest.raises(ValueError, match="does not match"):
        load_mask(item.mask, load_photo(item.photo).shape)


def test_the_outline_helper_finds_a_product_on_a_plain_background(pack):
    from tools.make_product_masks import outline

    product = pack[1]["shampoo"]
    guess = outline(product.photo)
    overlap = (guess & product.mask).sum() / (guess | product.mask).sum()
    assert overlap > 0.95


def test_the_pack_check_warns_about_a_product_without_details(tmp_path):
    from twisttest.image.check_pack import check_product

    item = load_pack(sample.write_pack(tmp_path, products=1))[0]
    assert check_product(item)[0] is True
    size = load_photo(item.photo).shape
    Image.new("RGB", (size[1], size[0]), "white").save(item.photo)
    located, text = check_product(item)
    assert not located and "TOO PLAIN" in text and "not read: 500ml, fresh, shampoo" in text
