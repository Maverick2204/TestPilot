from calc.ops import add, clamp


def test_add():
    assert add(1, 2) == 3


def test_clamp_inside():
    assert clamp(5, 0, 10) == 5
