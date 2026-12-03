from __future__ import annotations

import re
import sqlite3
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlite_vec import serialize_float32

from src.retrieval.documents.chunking import ChunkConfig
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex


class FixtureEmbedder:
    revision = "fixture-embedding-v1"

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.invalid_vector = False

    def token_offsets(self, text):
        return [match.span() for match in re.finditer(r"\S+", text)]

    def embed(self, texts):
        self.batches.append(list(texts))
        vectors = [[8.0, 0.0] if "travel" in text.lower() else [0.0, 8.0] for text in texts]
        if self.invalid_vector:
            vectors[-1] = [0.0, 0.0]
        return vectors


def write_pdf(path: Path) -> None:
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for message in (b"Office visits", b"Travel receipts"):
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 25 250 Td (" + message + b") Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_outline_item(title="Travel", page_number=1)
    writer.write(path)


class DocumentIngestionTests(TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "documents"
        self.source.mkdir()
        self.index = DocumentIndex(self.root / "document_index.db")
        self.embedder = FixtureEmbedder()
        self.ingestor = DocumentIngestor(self.index, self.embedder, chunks=ChunkConfig(4, 1), batch_size=2)

    def ingest(self, *, permissions=("group:all",), overrides=None):
        return {item.path: item for item in self.ingestor.ingest_directory(
            self.source, source_id="company", default_permissions=permissions, permissions_by_path=overrides,
        )}

    def test_indexes_all_formats_with_locations_and_searchable_vectors(self) -> None:
        write_pdf(self.source / "pdf.pdf")
        docx = Document()
        docx.add_heading("Hours", level=1)
        docx.add_paragraph("Office opens on Mondays")
        docx.add_table(rows=1, cols=1).cell(0, 0).text = "Office information"
        docx.save(self.source / "word.docx")
        (self.source / "notes.txt").write_text("Office one two three four five six", encoding="utf-8")
        (self.source / "policy.md").write_text("# Travel\n\nTravel costs need receipts\n\n# Leave\n\nTwo weeks", encoding="utf-8")
        (self.source / "skip.csv").write_text("Other content", encoding="utf-8")
        results = self.ingest()
        self.assertEqual({path: item.status for path, item in results.items()}, {
            "pdf.pdf": "indexed", "word.docx": "indexed", "notes.txt": "indexed", "policy.md": "indexed",
        })
        chunks = {
            path: self.index.chunks_for(item.document_id, principals=["group:all"]) for path, item in results.items()
        }
        self.assertEqual([item.block.page_number for item in chunks["pdf.pdf"]], [1, 2])
        self.assertEqual([item.block.section for item in chunks["pdf.pdf"]], [None, "Travel"])
        self.assertEqual([item.block.section for item in chunks["policy.md"]], ["Travel", "Travel", "Leave"])
        self.assertTrue(all(item.block.section == "Hours" for item in chunks["word.docx"]))
        self.assertIn("Office information", " ".join(item.block.text for item in chunks["word.docx"]))
        self.assertEqual([item.block.text for item in chunks["notes.txt"]], ["Office one two three", "three four five six"])
        record = chunks["pdf.pdf"][0].document
        self.assertEqual((record.filename, record.version, record.permissions), ("pdf.pdf", 1, ("group:all",)))
        self.assertTrue(record.ingested_at.endswith("+00:00"))
        with self.index._connect() as db:
            row = db.execute("""
                SELECT rowid, distance FROM document_vectors WHERE embedding MATCH ? AND k = 1
            """, (serialize_float32([1.0, 0.0]),)).fetchone()
            self.assertAlmostEqual(row["distance"], 0)
            self.assertGreater(db.execute("SELECT COUNT(*) FROM document_vectors").fetchone()[0], 4)

    def test_duplicate_files_share_embeddings_but_keep_separate_access(self) -> None:
        for name in ("a.md", "b.markdown"):
            (self.source / name).write_text("# Benefits\n\nTravel claims", encoding="utf-8")
        overrides = {"a.md": ["group:finance"], "b.markdown": ["group:employee"]}
        results = self.ingest(permissions=(), overrides=overrides)
        a, b = results["a.md"], results["b.markdown"]
        self.assertEqual((a.status, b.status), ("indexed", "duplicate"))
        self.assertEqual(len(self.embedder.batches), 1)
        self.assertNotEqual(a.document_id, b.document_id)
        self.assertFalse(self.index.chunks_for(a.document_id, principals=["group:employee"]))
        self.assertTrue(self.index.chunks_for(b.document_id, principals=["group:employee"]))
        document = self.index.document("company", "a.md")
        with patch("src.retrieval.documents.ingest.parse_document") as parse:
            self.assertEqual(self.ingest(overrides=overrides)["a.md"].status, "unchanged")
            updated = self.ingest(overrides={**overrides, "a.md": []})["a.md"]
            self.assertEqual((updated.status, updated.version), ("permissions_updated", 1))
            parse.assert_not_called()
        self.assertFalse(self.index.chunks_for(a.document_id, principals=["group:finance"]))
        self.assertEqual(self.index.document("company", "a.md").artifact, document.artifact)

    def test_updates_are_versioned_and_replaced_vectors_are_removed(self) -> None:
        path = self.source / "policy.txt"
        path.write_text("Office policy", encoding="utf-8")
        first = self.ingest()["policy.txt"]
        first_chunks = self.index.chunks_for(first.document_id, principals=["group:all"])
        path.write_text("Travel policy", encoding="utf-8")
        revised = self.ingest()["policy.txt"]
        self.assertEqual((revised.document_id, revised.version), (first.document_id, 2))
        revised_chunks = self.index.chunks_for(first.document_id, principals=["group:all"])
        self.assertNotEqual(first_chunks[0].chunk_id, revised_chunks[0].chunk_id)
        self.assertEqual(revised_chunks[0].block.text, "Travel policy")
        with self.index._connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM document_vectors").fetchone()[0], 1)

    def test_embedding_revision_invalidates_reuse_without_changing_document_version(self) -> None:
        (self.source / "policy.txt").write_text("Office policy", encoding="utf-8")
        first = self.ingest()["policy.txt"]
        before = self.index.document("company", "policy.txt")
        self.embedder.revision = "fixture-embedding-v2"
        refreshed = self.ingest()["policy.txt"]
        self.assertEqual((refreshed.status, refreshed.document_id, refreshed.version), ("indexed", first.document_id, 1))
        after = self.index.document("company", "policy.txt")
        self.assertEqual(before.artifact.content_hash, after.artifact.content_hash)
        self.assertNotEqual(before.artifact.artifact_id, after.artifact.artifact_id)
        self.assertEqual(len(self.embedder.batches), 2)

    def test_failed_update_rolls_back_index_and_preserves_revocations(self) -> None:
        path = self.source / "policy.txt"
        path.write_text("Office policy", encoding="utf-8")
        first = self.ingest(permissions=("group:all", "group:former"))["policy.txt"]
        path.write_text("Travel costs must be approved before submission", encoding="utf-8")
        self.embedder.invalid_vector = True
        failed = self.ingest(permissions=("group:all", "group:new"))["policy.txt"]
        self.assertEqual(failed.status, "failed")
        self.assertIn("invalid vector", failed.error)
        visible = self.index.chunks_for(first.document_id, principals=["group:all"])
        self.assertEqual((visible[0].document.version, visible[0].block.text), (1, "Office policy"))
        self.assertFalse(self.index.chunks_for(first.document_id, principals=["group:former", "group:new"]))
        with self.index._connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM document_vectors").fetchone()[0], 1)

    def test_bad_or_oversized_documents_do_not_block_other_files(self) -> None:
        (self.source / "broken.pdf").write_bytes(b"not a PDF")
        (self.source / "blank.txt").write_bytes(b"  \n ")
        (self.source / "large.md").write_bytes(b"x" * 65)
        (self.source / "ok.txt").write_text("Internal policy", encoding="utf-8")
        self.ingestor = DocumentIngestor(self.index, self.embedder, max_file_bytes=64)
        results = self.ingest(permissions=())
        self.assertEqual(results["ok.txt"].status, "indexed")
        self.assertFalse(self.index.chunks_for(results["ok.txt"].document_id, principals=["group:all"]))
        self.assertIn("Could not parse", results["broken.pdf"].error)
        self.assertIn("No extractable text", results["blank.txt"].error)
        self.assertIn("file limit", results["large.md"].error)

    def test_cannot_reuse_a_business_database_as_the_document_index(self) -> None:
        path = self.root / "college.db"
        db = sqlite3.connect(path)
        try:
            db.execute("CREATE TABLE students (name TEXT)")
            with self.assertRaisesRegex(ValueError, "separate document index"):
                DocumentIndex(path)
            self.assertEqual(db.execute("SELECT name FROM sqlite_schema").fetchall(), [("students",)])
        finally:
            db.close()
