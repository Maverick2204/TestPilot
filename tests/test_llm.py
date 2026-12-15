import json

from testpilot.llm import GeneratedTests, salvage, strip_fences


def test_generated_tests_assembles_a_module():
    g = GeneratedTests(imports="from m import f", tests=["def test_a():\n    assert f(1) == 2\n", "def test_b(): pass"])
    assert g.code == "from m import f\n\n\ndef test_a():\n    assert f(1) == 2\n\n\ndef test_b(): pass\n"


def test_generated_tests_schema_bounds_the_list():
    assert GeneratedTests.model_json_schema()["properties"]["tests"]["maxItems"] == 8


def test_salvage_keeps_complete_tests_from_truncated_json():
    tests = ['def test_a():\n    assert f("x") == 2', "def test_b():\n    assert f(2) == 3", "def test_c():\n    ass"]
    raw = json.dumps({"imports": "from m import f", "tests": tests})
    raw = raw[: raw.index("ass\"]")]  # cut inside test_c
    assert salvage(raw) == GeneratedTests(imports="from m import f", tests=tests[:2]).code


def test_salvage_gives_up_on_garbage():
    assert salvage("no json here") == ""
    assert salvage('{"imports": "import os", "tests": ["def test_x(') == ""


def test_strip_fences():
    assert strip_fences("```python\ndef test_x():\n    pass\n```") == "def test_x():\n    pass\n"
    assert strip_fences("def test_x(): pass") == "def test_x(): pass\n"
