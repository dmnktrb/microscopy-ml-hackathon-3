import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from segq.download import VOLUMES, download_volumes, fetch


class DownloadTests(unittest.TestCase):
    def test_volume_checksums_match_notebook(self):
        self.assertEqual(
            VOLUMES["cryo"],
            ("24830753", "CryoET_Synaptic_Vesicle.zip",
             "2ff6a8be6d3638fdb7cb2aba563d613b"),
        )
        self.assertEqual(
            VOLUMES["placenta"],
            ("24831145", "dataset.zip", "77b75b0c1a09e8e373da3d3d954716d4"),
        )

    def test_fetch_downloads_verifies_and_removes_partial(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "file.bin"
        payload = b"hello"
        checksum = hashlib.md5(payload).hexdigest()
        with patch("segq.download.urlopen", return_value=BytesIO(payload)):
            fetch("https://example.invalid/file.bin", path, checksum)
        self.assertEqual(path.read_bytes(), payload)
        self.assertFalse(path.with_name("file.bin.part").exists())

        # Existing valid files are verified without a network call.
        with patch("segq.download.urlopen", side_effect=AssertionError("network")):
            fetch("https://example.invalid/file.bin", path, checksum)

    def test_fetch_rejects_bad_checksum(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "file.bin"
        with patch("segq.download.urlopen", return_value=BytesIO(b"hello")):
            with self.assertRaisesRegex(ValueError, "checksum"):
                fetch("https://example.invalid/file.bin", path, "0" * 32)
        self.assertFalse(path.exists())
        self.assertFalse(path.with_name("file.bin.part").exists())

    def test_download_volumes_rejects_unknown(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with self.assertRaisesRegex(ValueError, "Unknown dataset"):
            download_volumes(Path(tmp.name), ["cryo", "unknown"])
