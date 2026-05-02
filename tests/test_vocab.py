from ohmr.data.vocab import Vocabulary


def test_vocab_size():
    v = Vocabulary()
    assert 50 < len(v) < 500, f"Vocab size {len(v)} out of range"


def test_special_token_ids():
    v = Vocabulary()
    assert v.PAD_ID == 0
    assert v.SOS_ID == 1
    assert v.EOS_ID == 2
    assert v.BLANK_ID == 3
    assert v.token_to_id["<pad>"] == 0
    assert v.token_to_id["<sos>"] == 1
    assert v.token_to_id["<eos>"] == 2
    assert v.token_to_id["<blank>"] == 3


def test_roundtrip():
    v = Vocabulary()
    tokens = [
        "<sos>", "clef-G2", "keysig-0", "timesig-4/4",
        "note-C4-4", "note-G4-8", "note-E5-4.", "rest-2",
        "barline",
        "note-F#4-8", "note-Bb5-2", "rest-16",
        "<eos>",
    ]
    ids = v.encode(tokens)
    assert v.decode(ids) == tokens


def test_all_tokens_unique():
    v = Vocabulary()
    assert len(v.token_to_id) == len(v.id_to_token)
