import json

from testpilot.llm import salvage, strip_fences


def test_salvage_keeps_complete_tests_from_truncated_json():
    code = "from m import f\n\ndef test_a():\n    assert f(1) == 2\n\ndef test_b():\n    assert f(\"x\") == 3\n"
    raw = json.dumps({"code": code + "\ndef test_c():\n    assert f(2) == 4\n"})[:-20]  # cut mid test_c
    assert salvage(raw) == code


def test_salvage_gives_up_on_garbage():
    assert salvage("no json here") == ""
    assert salvage('{"code": "import os') == ""


def test_strip_fences():
    assert strip_fences("```python\ndef test_x():\n    pass\n```") == "def test_x():\n    pass\n"
    assert strip_fences("def test_x(): pass") == "def test_x(): pass\n"
