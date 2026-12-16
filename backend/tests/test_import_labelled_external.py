import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import import_labelled_external as ile  # noqa: E402


def test_polygon_becomes_bounding_box():
    assert ile.to_box(['0.1', '0.2', '0.5', '0.2', '0.5', '0.6']) == pytest.approx([0.3, 0.4, 0.4, 0.4])
    assert ile.to_box(['0.5', '0.5', '0.2', '0.2']) == pytest.approx([0.5, 0.5, 0.2, 0.2])
    assert ile.to_box(['0.5', '0.5', '0', '0.2']) is None


def test_mapping_drop_and_unknown_class():
    names = ['hop xop', 'toc bui ban', 'la']
    lines, _ = ile.convert('0 0.5 0.5 0.2 0.2\n', names, {'hop xop': 'styrofoam'}, {'toc bui ban'})
    assert lines == ['9 0.500000 0.500000 0.200000 0.200000']
    assert ile.convert('0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n', names, {'hop xop': 'styrofoam'}, {'toc bui ban'})[0] is None
    with pytest.raises(SystemExit):
        ile.convert('2 0.5 0.5 0.2 0.2\n', names, {'hop xop': 'styrofoam'}, set())
