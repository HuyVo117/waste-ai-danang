import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'eval'))
import run_eval as ev  # noqa: E402

LOCK = ['bottle_jar', 'can', 'cup', 'carton', 'cap_lid', 'bag_film_wrapper', 'paper', 'cigarette', 'other_litter']


def test_same_taxonomy_is_identity():
    assert ev.class_remap(LOCK, LOCK).tolist() == list(range(9))


def test_v7_extra_classes_merge_into_other_litter():
    assert ev.class_remap(LOCK + ['styrofoam', 'medical'], LOCK).tolist() == list(range(9)) + [8, 8]


def test_unknown_or_reordered_classes_refused():
    with pytest.raises(SystemExit):
        ev.class_remap(LOCK + ['battery'], LOCK)
    with pytest.raises(SystemExit):
        ev.class_remap(LOCK[::-1], LOCK)
