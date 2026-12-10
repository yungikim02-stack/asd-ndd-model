from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hwang_author_metadata import enrich_hwang_obs, load_author_aliases, multiome_alias_map


def test_official_table_aliases_and_direct_join(tmp_path):
    table = tmp_path / "samples.tsv"
    pd.DataFrame([
        {"Dataset": "RNA/ATAC", "Sample": "MS1/MS2", "Region": "dlPFC", "Condition": "CON", "Condition-S": "CON", "Sex": "F", "Overlap with RNA/ATAC": "", "AgeDeath": "25", "RIN": "8", "PMI": "20", "Ancestry": "W", "Smoking": "N", "Antidepressant": "N"},
        {"Dataset": "Multiome", "Sample": "RT1", "Region": "dlPFC", "Condition": "MDD", "Condition-S": "MDD", "Sex": "M", "Overlap with RNA/ATAC": "Y", "AgeDeath": "25", "RIN": "8", "PMI": "20", "Ancestry": "W", "Smoking": "N", "Antidepressant": "N"},
    ]).to_csv(table, sep="\t", index=False)
    aliases = load_author_aliases(table)
    obs = pd.DataFrame({"dataset": ["hwang2025_snrna", "hwang2025_snmultiome", "other"], "source_cell_id": ["MS1-ACGT", "ACGT-1", "x"], "library_id": ["h::MS1", "h::RT1", "x"], "diagnosis_original": ["", "", "ASD"], "donor_id": ["", "", "person1"]}, index=["a", "b", "c"])
    out = enrich_hwang_obs(obs, aliases)
    assert out.loc["a", "diagnosis"] == "Control"
    assert out.loc["a", "donor_id"] == "hwang2025::RNA_ATAC::MS1"
    assert out.loc["b", "diagnosis"] == "MDD"
    assert out.loc["b", "donor_id"] == ""
    assert "unresolved" in out.loc["b", "donor_mapping_status"]
    assert out.loc["c", "donor_id"] == "person1"
    assert obs.loc["a", "diagnosis_original"] == ""
    obs.loc["a", "diagnosis_original"] = "PTSD"
    with pytest.raises(ValueError, match="disagree"):
        enrich_hwang_obs(obs, aliases)


def test_non_hwang_passes_without_columns():
    obs = pd.DataFrame({"dataset": ["velmeshev2019"], "n": [42]})
    pd.testing.assert_frame_equal(obs, enrich_hwang_obs(obs, pd.DataFrame()))


def test_rt_zero_padding_is_explicit_unambiguous_only():
    aliases = pd.DataFrame({"Dataset": ["Multiome", "Multiome"], "author_sample_id": ["RT00460N", "RT00461N"]})
    assert multiome_alias_map(["RT0460N", "RT0461N", "RT0464N", "other460"], aliases) == {"RT0460N": "RT00460N", "RT0461N": "RT00461N"}
    ambiguous = pd.concat([aliases, pd.DataFrame({"Dataset": ["Multiome"], "author_sample_id": ["RT0460N"]})], ignore_index=True)
    assert "RT000460N" not in multiome_alias_map(["RT000460N"], ambiguous)
