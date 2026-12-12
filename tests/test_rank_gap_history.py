"""Checks for the KGS history used by targeted collection."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from kenggo.rank_gap_history import _archive_request, _monthly_cache, _prior_inspections


class RankGapHistoryTests(unittest.TestCase):
    def test_unopened_listings_never_override_known_inspection(self):
        blocked = _prior_inspections(
            {"already_seen"}, {"listing_only", "already_seen", "opened_this_time", "confirmed_later"},
            {"listing_only", "already_seen", "confirmed_later"}, {"confirmed_later", "sealed"})
        self.assertEqual(blocked, {"already_seen", "opened_this_time", "confirmed_later", "sealed"})

    def test_archive_requests_normalize_case_and_month(self):
        page = "https://www.gokgs.com/gameArchives.jsp?user=Sample&month=03&year=2025"
        archive = "https://www.gokgs.com/servlet/archives/en_US/Sample-all-2025-3.zip"
        self.assertEqual(_archive_request(page), ("sample-2025-03", "page"))
        self.assertEqual(_archive_request(archive), ("sample-2025-03", "bundle"))
        for outside in (page.replace("2025", "2024"), page.replace("03", "13"),
                        page.replace("www.gokgs.com", "example.com")):
            self.assertIsNone(_archive_request(outside))

    def test_failed_requests_count_as_queried_and_partial_bytes_are_not_cache_pins(self):
        page = "https://www.gokgs.com/gameArchives.jsp?user=Other&month=9&year=2025"
        url = "https://www.gokgs.com/servlet/archives/en_US/MixedCase-all-2025-8.zip"
        content = b"complete archive"
        pin = hashlib.sha256(content).hexdigest()
        rows = [{"url": page, "status": 503}, {"url": url, "status": 200, "error": "TimeoutError",
                                                "sha256": hashlib.sha256(content[:3]).hexdigest()},
                {"url": url, "status": 200, "sha256": pin}]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = folder / "MixedCase-2025-08.zip"
            archive.write_bytes(content)
            months, bundles = set(), {}
            journal = "\n".join(json.dumps(row) for row in rows)
            _monthly_cache(folder, journal, months, bundles)
            self.assertEqual(months, {"other-2025-09", "mixedcase-2025-08"})
            self.assertEqual(bundles, {"mixedcase-2025-08": {"path": str(archive), "sha256": pin}})
            archive.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "differs"):
                _monthly_cache(folder, journal, set(), {})

    def test_protected_month_does_not_open_cached_bytes(self):
        url = "https://www.gokgs.com/servlet/archives/en_US/Sample-all-2025-11.zip"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "Sample-2025-11.zip").write_bytes(b"sealed")
            months, bundles = set(), {}
            _monthly_cache(folder, json.dumps({"url": url, "status": 200}), months, bundles)
            self.assertEqual(months, {"sample-2025-11"})
            self.assertFalse(bundles)
