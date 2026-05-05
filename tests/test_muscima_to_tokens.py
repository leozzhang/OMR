"""Unit tests for muscima_to_tokens helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ohmr.data.muscima_to_tokens import (
    accidental_for_notehead,
    duration_for_notehead,
    get_staff_lines,
    key_sig_token,
    notehead_position,
    position_to_pitch,
    rest_token,
    staff_to_tokens,
    time_sig_token,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_node(
    id: int,
    class_name: str,
    top: int,
    left: int,
    bottom: int,
    right: int,
    outlinks: list[int] | None = None,
    inlinks: list[int] | None = None,
):
    return SimpleNamespace(
        id=id,
        class_name=class_name,
        top=top,
        left=left,
        bottom=bottom,
        right=right,
        outlinks=outlinks or [],
        inlinks=inlinks or [],
    )


def make_staff_and_lines(staff_id: int = 0, top: int = 100, bottom: int = 140) -> tuple:
    """Return (staff_node, 5 staffLine nodes).

    Lines are spaced evenly between top and bottom.
    """
    step = (bottom - top) / 4
    lines = []
    for i in range(5):
        y = int(top + i * step)
        lines.append(make_node(staff_id + 1 + i, "staffLine", y, 0, y + 2, 400))
    staff = make_node(staff_id, "staff", top, 0, bottom, 400, outlinks=[n.id for n in lines])
    return staff, lines


# ---------------------------------------------------------------------------
# Helper 1: get_staff_lines
# ---------------------------------------------------------------------------


def test_get_staff_lines_returns_five_sorted_bottom_first():
    staff, lines = make_staff_and_lines(top=100, bottom=140)
    all_nodes = [staff] + lines
    result = get_staff_lines(staff, all_nodes)
    assert result is not None
    assert len(result) == 5
    # Bottom-first: Y centers should be descending
    ys = [(n.top + n.bottom) / 2 for n in result]
    assert ys == sorted(ys, reverse=True)


def test_get_staff_lines_wrong_count_returns_none():
    # Staff with only 3 staffLine outlinks
    lines = [make_node(i + 1, "staffLine", 100 + i * 10, 0, 102 + i * 10, 400) for i in range(3)]
    staff = make_node(0, "staff", 100, 0, 140, 400, outlinks=[n.id for n in lines])
    all_nodes = [staff] + lines
    assert get_staff_lines(staff, all_nodes) is None


# ---------------------------------------------------------------------------
# Helper 2: notehead_position
# ---------------------------------------------------------------------------


def _make_lines_at_ys(ys: list[int]):
    """Make 5 mock staffLine nodes at specific Y center positions, bottom-first."""
    return [
        make_node(i, "staffLine", y - 1, 0, y + 1, 400)
        for i, y in enumerate(ys)
    ]


def test_notehead_position_on_bottom_line():
    # Lines at Y 200, 190, 180, 170, 160 (bottom-first, descending)
    ys = [200, 190, 180, 170, 160]
    lines = _make_lines_at_ys(ys)
    # Notehead centered at bottom line (Y=200)
    nh = make_node(99, "noteheadFull", 199, 0, 201, 10)
    assert notehead_position(nh, lines) == 0


def test_notehead_position_on_top_line():
    ys = [200, 190, 180, 170, 160]
    lines = _make_lines_at_ys(ys)
    # Notehead at top line (Y=160) → position 8
    nh = make_node(99, "noteheadFull", 159, 0, 161, 10)
    assert notehead_position(nh, lines) == 8


def test_notehead_position_in_first_space():
    ys = [200, 190, 180, 170, 160]
    lines = _make_lines_at_ys(ys)
    # First space above bottom line: Y = 200 - 5 = 195 → position 1
    nh = make_node(99, "noteheadFull", 194, 0, 196, 10)
    assert notehead_position(nh, lines) == 1


def test_notehead_position_middle_line():
    ys = [200, 190, 180, 170, 160]
    lines = _make_lines_at_ys(ys)
    # Middle line at Y=180 → position 4
    nh = make_node(99, "noteheadFull", 179, 0, 181, 10)
    assert notehead_position(nh, lines) == 4


# ---------------------------------------------------------------------------
# Helper 3: position_to_pitch
# ---------------------------------------------------------------------------


def test_position_to_pitch_E4():
    assert position_to_pitch(0) == ("E", 4)


def test_position_to_pitch_F4():
    assert position_to_pitch(1) == ("F", 4)


def test_position_to_pitch_G4():
    assert position_to_pitch(2) == ("G", 4)


def test_position_to_pitch_B4():
    assert position_to_pitch(4) == ("B", 4)


def test_position_to_pitch_C5():
    assert position_to_pitch(5) == ("C", 5)


def test_position_to_pitch_F5():
    assert position_to_pitch(8) == ("F", 5)


def test_position_to_pitch_ledger_below():
    # Position -1 = D4 (one half-step below bottom line E4)
    assert position_to_pitch(-1) == ("D", 4)
    # Position -2 = C4
    assert position_to_pitch(-2) == ("C", 4)


# ---------------------------------------------------------------------------
# Helper 4: accidental_for_notehead
# ---------------------------------------------------------------------------


def test_accidental_sharp():
    acc_node = make_node(10, "accidentalSharp", 0, 0, 10, 10)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert accidental_for_notehead(nh, {10: acc_node}) == "#"


def test_accidental_flat():
    acc_node = make_node(10, "accidentalFlat", 0, 0, 10, 10)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert accidental_for_notehead(nh, {10: acc_node}) == "b"


def test_accidental_natural():
    acc_node = make_node(10, "accidentalNatural", 0, 0, 10, 10)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert accidental_for_notehead(nh, {10: acc_node}) == "n"


def test_accidental_none():
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[])
    assert accidental_for_notehead(nh, {}) == ""


# ---------------------------------------------------------------------------
# Helper 5: duration_for_notehead
# ---------------------------------------------------------------------------


def test_duration_whole():
    nh = make_node(1, "noteheadWhole", 0, 0, 10, 10)
    assert duration_for_notehead(nh, {}) == "1"


def test_duration_half():
    nh = make_node(1, "noteheadHalf", 0, 0, 10, 10)
    assert duration_for_notehead(nh, {}) == "2"


def test_duration_quarter_no_beams():
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[])
    assert duration_for_notehead(nh, {}) == "4"


def test_duration_eighth_one_beam():
    beam = make_node(10, "beam", 0, 0, 5, 50)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert duration_for_notehead(nh, {10: beam}) == "8"


def test_duration_sixteenth_two_beams():
    b1 = make_node(10, "beam", 0, 0, 5, 50)
    b2 = make_node(11, "beam", 6, 0, 11, 50)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10, 11])
    assert duration_for_notehead(nh, {10: b1, 11: b2}) == "16"


def test_duration_eighth_flag():
    flag = make_node(10, "flag8thDown", 0, 0, 10, 5)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert duration_for_notehead(nh, {10: flag}) == "8"


def test_duration_dotted_quarter():
    dot = make_node(10, "augmentationDot", 0, 0, 5, 5)
    nh = make_node(1, "noteheadFull", 0, 0, 10, 10, outlinks=[10])
    assert duration_for_notehead(nh, {10: dot}) == "4."


def test_duration_dotted_whole_returns_string():
    # duration_for_notehead returns the raw duration; validity is checked by caller
    dot = make_node(10, "augmentationDot", 0, 0, 5, 5)
    nh = make_node(1, "noteheadWhole", 0, 0, 10, 10, outlinks=[10])
    assert duration_for_notehead(nh, {10: dot}) == "1."


# ---------------------------------------------------------------------------
# Helper 6: key_sig_token
# ---------------------------------------------------------------------------


def test_key_sig_zero():
    ks = make_node(1, "keySignature", 0, 0, 10, 30, outlinks=[])
    assert key_sig_token(ks, {}) == "keysig-0"


def test_key_sig_one_sharp():
    sharp = make_node(10, "accidentalSharp", 0, 0, 10, 10)
    ks = make_node(1, "keySignature", 0, 0, 10, 30, outlinks=[10])
    assert key_sig_token(ks, {10: sharp}) == "keysig-1s"


def test_key_sig_one_flat():
    flat = make_node(10, "accidentalFlat", 0, 0, 10, 10)
    ks = make_node(1, "keySignature", 0, 0, 10, 30, outlinks=[10])
    assert key_sig_token(ks, {10: flat}) == "keysig-1f"


def test_key_sig_two_sharps_returns_none():
    s1 = make_node(10, "accidentalSharp", 0, 0, 10, 10)
    s2 = make_node(11, "accidentalSharp", 0, 0, 10, 10)
    ks = make_node(1, "keySignature", 0, 0, 10, 30, outlinks=[10, 11])
    assert key_sig_token(ks, {10: s1, 11: s2}) is None


# ---------------------------------------------------------------------------
# Helper 7: time_sig_token
# ---------------------------------------------------------------------------


def test_time_sig_common():
    ts = make_node(1, "timeSigCommon", 0, 0, 20, 15)
    assert time_sig_token(ts, {}) == "timesig-4/4"


def test_time_sig_cut_returns_none():
    ts = make_node(1, "timeSigCutCommon", 0, 0, 20, 15)
    assert time_sig_token(ts, {}) is None


def test_time_sig_unknown_returns_none():
    ts = make_node(1, "timeSignature", 0, 0, 20, 15, outlinks=[])
    assert time_sig_token(ts, {}) is None


# ---------------------------------------------------------------------------
# Helper 8: rest_token
# ---------------------------------------------------------------------------


def test_rest_quarter():
    r = make_node(1, "restQuarter", 0, 0, 20, 10, outlinks=[])
    assert rest_token(r, {}) == "rest-4"


def test_rest_eighth():
    r = make_node(1, "rest8th", 0, 0, 20, 10, outlinks=[])
    assert rest_token(r, {}) == "rest-8"


def test_rest_whole():
    r = make_node(1, "restWhole", 0, 0, 10, 20, outlinks=[])
    assert rest_token(r, {}) == "rest-1"


def test_rest_32nd_returns_oov_token():
    # rest_token returns the raw token; validity is checked by caller
    r = make_node(1, "rest32nd", 0, 0, 20, 10, outlinks=[])
    assert rest_token(r, {}) == "rest-32"


def test_rest_dotted_quarter():
    dot = make_node(10, "augmentationDot", 0, 0, 5, 5)
    r = make_node(1, "restQuarter", 0, 0, 20, 10, outlinks=[10])
    assert rest_token(r, {10: dot}) == "rest-4."


# ---------------------------------------------------------------------------
# Helper 9: staff_to_tokens (integration)
# ---------------------------------------------------------------------------


def _build_simple_staff():
    """Build a staff with: gClef, keySignature(0), timeSigCommon, 2 noteheadFull on E4/G4."""
    # Staff lines at Y=200,190,180,170,160 (bottom to top)
    staff, lines = make_staff_and_lines(top=160, bottom=200)
    # IDs 0-5 used by staff + lines; continue from 6
    clef = make_node(6, "gClef", 160, 5, 200, 25)
    ks = make_node(7, "keySignature", 160, 26, 200, 40, outlinks=[])
    ts = make_node(8, "timeSigCommon", 160, 41, 200, 55)
    # E4 = bottom line (Y=200), G4 = 2nd line (Y=180)
    nh1 = make_node(9, "noteheadFull", 199, 60, 201, 70, outlinks=[])   # E4 quarter (bottom line)
    nh2 = make_node(10, "noteheadFull", 190, 80, 192, 90, outlinks=[])  # G4 quarter (2nd line)
    all_nodes = [staff] + lines + [clef, ks, ts, nh1, nh2]
    return staff, all_nodes


def test_staff_to_tokens_simple():
    staff, all_nodes = _build_simple_staff()
    tokens, reason = staff_to_tokens(staff, all_nodes)
    assert reason is None
    assert tokens[0] == "<sos>"
    assert tokens[-1] == "<eos>"
    assert "clef-G2" in tokens
    assert "keysig-0" in tokens
    assert "timesig-4/4" in tokens
    assert "note-E4-4" in tokens
    assert "note-G4-4" in tokens


def test_staff_to_tokens_no_staff_lines_returns_skip():
    # Staff with 0 outlinks
    staff = make_node(0, "staff", 100, 0, 140, 400, outlinks=[])
    clef = make_node(1, "gClef", 100, 5, 140, 25)
    _, reason = staff_to_tokens(staff, [staff, clef])
    assert reason == "no_staff_lines"


def test_staff_to_tokens_no_clef_returns_skip():
    staff, lines = make_staff_and_lines()
    all_nodes = [staff] + lines
    _, reason = staff_to_tokens(staff, all_nodes)
    assert reason == "no_gClef"


def test_staff_to_tokens_two_sharp_keysig_oov():
    # Two-sharp key sig (D major: F# C#) — out-of-vocab, should return keysig_oov
    staff, lines = make_staff_and_lines(top=160, bottom=200)
    clef = make_node(6, "gClef", 160, 5, 200, 25)
    s1 = make_node(7, "accidentalSharp", 165, 30, 175, 40)
    s2 = make_node(8, "accidentalSharp", 165, 35, 175, 45)
    ks = make_node(9, "keySignature", 160, 26, 200, 50, outlinks=[7, 8])
    all_nodes = [staff] + lines + [clef, s1, s2, ks]
    tokens, reason = staff_to_tokens(staff, all_nodes)
    assert reason == "keysig_oov"
    assert tokens == []
