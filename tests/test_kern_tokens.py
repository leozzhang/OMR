import pytest

from ohmr.data.kern_tokens import kern_to_tokens, tokens_to_kern

EXAMPLES = [
    # 1. Simple C major quarter notes with barline
    ["<sos>", "clef-G2", "keysig-0", "timesig-4/4",
     "note-C4-4", "note-D4-4", "note-E4-4", "note-F4-4",
     "barline",
     "note-G4-4", "note-A4-4", "note-B4-4", "note-C5-4",
     "<eos>"],

    # 2. G major with F# sharp and mixed durations
    ["<sos>", "clef-G2", "keysig-1s", "timesig-4/4",
     "note-F#4-8", "note-G4-8", "note-A4-4", "note-B4-2",
     "<eos>"],

    # 3. F major with Bb and 3/4 time
    ["<sos>", "clef-G2", "keysig-1f", "timesig-3/4",
     "note-Bb4-4", "note-C5-4", "note-D5-4",
     "<eos>"],

    # 4. Rests of various durations
    ["<sos>", "clef-G2", "keysig-0", "timesig-4/4",
     "rest-4", "note-C4-4", "rest-2",
     "<eos>"],

    # 5. Dotted notes, octave 5, explicit natural accidental, C6
    ["<sos>", "clef-G2", "keysig-1s", "timesig-4/4",
     "note-C5-4.", "note-D5-8", "note-Fn5-2",
     "barline",
     "note-C6-1",
     "<eos>"],
]


@pytest.mark.parametrize("tokens", EXAMPLES)
def test_roundtrip(tokens):
    kern = tokens_to_kern(tokens)
    recovered = kern_to_tokens(kern)
    assert recovered == tokens, f"\nKern:\n{kern}\nExpected: {tokens}\nGot:      {recovered}"


def test_kern_header_and_terminator():
    tokens = ["<sos>", "clef-G2", "keysig-0", "timesig-4/4", "note-C4-1", "<eos>"]
    kern = tokens_to_kern(tokens)
    lines = kern.split("\n")
    assert lines[0] == "**kern"
    assert lines[-1] == "*-"


def test_barline_in_kern():
    tokens = ["<sos>", "clef-G2", "keysig-0", "timesig-4/4",
              "note-C4-1", "barline", "note-D4-1", "<eos>"]
    kern = tokens_to_kern(tokens)
    assert "=1" in kern


def test_all_rest_durations():
    for dur in ["16", "8", "4", "4.", "2", "1"]:
        tokens = ["<sos>", "clef-G2", "keysig-0", "timesig-4/4",
                  f"rest-{dur}", "<eos>"]
        kern = tokens_to_kern(tokens)
        assert f"{dur}r" in kern
        recovered = kern_to_tokens(kern)
        assert f"rest-{dur}" in recovered


def test_out_of_scope_key_raises():
    with pytest.raises(NotImplementedError):
        kern_to_tokens("**kern\n*clefG2\n*k[f#c#]\n4c\n*-")
