from app.text import chunk_text, extract_text


def test_extracts_and_normalizes_txt():
    assert extract_text(b"One   two\n\n\nThree", "contract.txt") == "One two\n\nThree"


def test_chunks_text_with_overlap():
    text = "Sentence one. " * 200
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)

