import chunking


def test_splits_where_the_topic_changes():
    protein = "Protein builds muscle. Try to eat some protein at each meal of the day. Protein also helps you feel full. " * 2
    squat = "The squat trains the legs. Keep your back straight and your chest up in a squat. A squat needs depth. " * 2
    chunks = chunking.semantic_chunk(protein + squat)
    assert len(chunks) > 1
    assert "squat" not in chunks[0].lower()
    assert "protein" not in chunks[-1].lower()


def test_empty_and_single_sentence():
    assert chunking.semantic_chunk("") == []
    assert chunking.semantic_chunk("Eat protein.") == ["Eat protein."]


def test_small_chunks_are_merged():
    assert chunking._merge_small_chunks(["aa", "bb", "cccccc", "d"], 5) == ["aa bb", "cccccc d"]


def test_large_chunks_split_between_words():
    text = " ".join(f"word{i}" for i in range(500))
    pieces = chunking._split_large_chunks([text], 100)
    assert all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces) == text
