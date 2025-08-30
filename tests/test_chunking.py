from utils.text_utils import chunk_text
def test_chunking_basic():
    text = "abc " * 1000
    chunks = chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 1
