"""The collection side of scripts/arena_publish.py, without the network."""

import argparse
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "arena_publish", Path(__file__).parents[1] / "scripts" / "arena_publish.py"
)
ap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap)

FIELDS = dict(event="sprint-2m", description="d", category="arena", source="x.onnx", mirror=None)


def _index():
    return {"policies": [ap.collection_entry({"policies": []}, "sprint-xl330-unilab-v1", "aa", **FIELDS)]}


def test_entry_fields_come_from_the_id():
    entry = ap.collection_entry(_index(), "sprint-dense2-xl330-unilab-v12", "bb", **FIELDS)
    assert (entry["stem"], entry["servos"], entry["trainer"], entry["version"]) == ("sprint-dense2", "xl330", "unilab", 12)
    assert entry["file"] == "policies/sprint-dense2-xl330-unilab-v12/sprint-dense2-xl330-unilab-v12.onnx"


def test_republishing_the_same_weights_is_a_no_op():
    assert ap.collection_entry(_index(), "sprint-xl330-unilab-v1", "aa", **FIELDS) is None


@pytest.mark.parametrize("policy_id, sha", [
    ("sprint-xl330-unilab-v1", "bb"),  # an ID never changes weights
    ("sprint-xl330-unilab-v2", "aa"),  # nor do the same weights take a second ID
    ("sprint-rocm-v1", "bb"),
    ("../x-xl330-unilab-v1", "bb"),
])
def test_refusals(policy_id, sha):
    with pytest.raises(SystemExit):
        ap.collection_entry(_index(), policy_id, sha, **FIELDS)


def test_index_is_rebuilt_between_its_markers():
    text = f"top\n{ap.INDEX_START}\nold\n{ap.INDEX_END}\nbottom\n"
    once = ap.with_index(text, _index()["policies"])
    assert "old" not in once and "sprint-xl330-unilab-v1" in once
    assert once.startswith("top\n") and once.endswith("\nbottom\n")
    assert ap.with_index(once, _index()["policies"]) == once


def test_the_next_id_of_a_line_and_reuse_of_its_weights():
    assert ap.policy_id_for(_index(), "sprint-xl330-unilab", "bb") == "sprint-xl330-unilab-v2"
    assert ap.policy_id_for(_index(), "sprint-xl330-unilab", "aa") == "sprint-xl330-unilab-v1"
    assert ap.policy_id_for(_index(), "tug-xl330-unilab", "bb") == "tug-xl330-unilab-v1"


def test_cards_name_the_right_source_and_keep_the_mirror_pointer():
    card = ap.readme("n", "d", "got-a-talent", "hd1910", "walk-hd1910-unilab-v1")
    assert "microduck_ft_unilab" in card and ap.REPO_URL not in card
    assert f"huggingface.co/{ap.COLLECTION}/tree/main/policies/walk-hd1910-unilab-v1" in card
    assert ap.COLLECTION not in ap.readme("n", "d", "sprint-2m")
    assert ap.manifest("n", "d", "got-a-talent", "perpetual", servo="hd1910")["robot"]["servos"] == "hd1910"


def test_source_is_relative_to_the_checkout():
    assert ap.source_path(Path(__file__)) == "tests/test_arena_publish.py"


def _args(**kw):
    return argparse.Namespace(**{"policy_id": None, "repo": None, "timeline": None, "collection": "u/c", **kw})


def test_what_is_entered():
    assert ap.entry_ref(_args(policy_id="a", repo="u/m")) == "u/c:policies/a/a.onnx"
    assert ap.entry_ref(_args(repo="u/m")) == "u/m"
    assert ap.entry_ref(_args(policy_id="a", repo="u/m", timeline=Path("t.json"))) == "u/m"
