"""A CIF that states no element symbol: the element is read from the label.

Until 2.1.2 a label with a capital after the symbol lost its second letter:
FeM2 was read as fluorine, SrX1 as sulfur, CaNa as carbon. The bundled BiPO4
file states no _atom_site_type_symbol, so it is the test case as it is: its
labels are rewritten in the style of mineral CIFs (BiM1, PTet, OBr1, ONb2)
and the analysis has to be the original's, site for site.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from facet.core import bv, cif, coordination

EXAMPLES = Path(__file__).resolve().parents[1] / "facet" / "data" / "examples"
BIPO4 = EXAMPLES / "bismuth_phosphate_BiPO4_cod9008088.cif"
RENAMED = {"Bi ": "BiM1 ", "P ": "PTet ", "O1 ": "OBr1 ", "O2 ": "ONb2 "}


def _rewritten(tmp_path, renamed) -> Path:
    lines = BIPO4.read_text(encoding="utf-8").splitlines()
    start = lines.index("_atom_site_U_iso_or_equiv") + 1
    for k in range(start, start + 4):
        for old, new in renamed.items():
            if lines[k].startswith(old):
                lines[k] = new + lines[k][len(old):]
    out = tmp_path / "relabelled.cif"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_the_file_states_no_element_symbol():
    assert "_atom_site_type_symbol" not in BIPO4.read_text(encoding="utf-8")


def test_mineral_style_labels_give_the_original_analysis(tmp_path):
    original = cif.read(BIPO4)
    relabelled = cif.read(_rewritten(tmp_path, RENAMED))
    assert [s.element for s in relabelled.sites] == ["Bi", "P", "O", "O"]
    assert [s.label for s in relabelled.sites] == ["BiM1", "PTet", "OBr1", "ONb2"]
    first = coordination.analyse_structure(original, bv.DEFAULT, cations_only=False)
    second = coordination.analyse_structure(relabelled, bv.DEFAULT, cations_only=False)
    for a, b in zip(first, second):
        assert (a.element, a.ox, a.cn_valence) == (b.element, b.ox, b.cn_valence)
        assert a.bvs == pytest.approx(b.bvs, rel=1e-12)
        assert a.phi == pytest.approx(b.phi, abs=1e-12)


def test_the_reading_says_which_elements_came_from_labels(tmp_path):
    relabelled = cif.read(_rewritten(tmp_path, RENAMED))
    note = next(n for n in relabelled.notes if "_atom_site_type_symbol" in n)
    assert note.startswith("4 site(s) state no _atom_site_type_symbol")
    for shown in ("BiM1 as Bi", "PTet as P", "OBr1 as O", "ONb2 as O"):
        assert shown in note


@pytest.mark.parametrize("label,element", [
    ("FeM2", "Fe"), ("SrX1", "Sr"), ("CaNa", "Ca")])
def test_the_three_labels_of_the_report(tmp_path, label, element):
    """The labels that were read as F, S and C, on a real file: the cation
    site of BiPO4 renamed, so the element read is checked by the reader."""
    relabelled = cif.read(_rewritten(tmp_path, {"Bi ": f"{label} "}))
    assert relabelled.sites[0].element == element
