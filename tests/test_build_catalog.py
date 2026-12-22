import datetime as dt
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import build_catalog as bc

TODAY = dt.date(2026, 12, 22)

README = """# Title
## Table of Contents
* [Python](#python)
## Python
#### Computer Vision
* [Live](https://github.com/o/live) - Good lib.
* [Old](https://github.com/o/old) - Stale lib.
* [Dep](https://github.com/o/dep) - Lib. **[Deprecated]**
* [Site](http://example.org) - Not on GitHub.
## Books
* [Book](https://github.com/o/book) - Not a framework.
"""


def status(committed="2026-12-01T00:00:00Z", archived=False):
    return {"isArchived": archived, "stargazerCount": 1500, "licenseInfo": {"spdxId": "MIT"},
            "defaultBranchRef": {"target": {"committedDate": committed}}}


class ParseTest(unittest.TestCase):
    def test_entries_carry_language_and_category(self):
        first = bc.parse(README)[0]
        self.assertEqual(
            (first["lang"], first["category"], first["name"], first["url"]),
            ("Python", "Computer Vision", "Live", "https://github.com/o/live"),
        )

    def test_toc_and_non_language_sections_are_ignored(self):
        self.assertEqual([e["name"] for e in bc.parse(README)], ["Live", "Old", "Dep", "Site"])

    def test_deprecated_marker_is_flagged(self):
        self.assertEqual([e["deprecated"] for e in bc.parse(README)], [False, False, True, False])


    def test_repeated_list_marker_is_still_an_entry(self):
        entries = bc.parse("## Python\n* * [Two](https://github.com/o/two) - x\n")
        self.assertEqual([e["name"] for e in entries], ["Two"])

    def test_link_line_that_cannot_be_parsed_is_reported(self):
        skipped = []
        bc.parse("## Python\nSee [X](https://github.com/o/x) too\n", skipped)
        self.assertEqual(skipped, ["See [X](https://github.com/o/x) too"])


class FactsTest(unittest.TestCase):
    def test_small_star_counts_are_not_rounded_to_zero(self):
        self.assertEqual(bc.facts({**status(), "stargazerCount": 7})[0], "7")

    def test_undetected_license_differs_from_unrecognised_one(self):
        self.assertEqual(bc.facts({**status(), "licenseInfo": None})[1], "not detected")
        self.assertEqual(bc.facts({**status(), "licenseInfo": {"spdxId": "NOASSERTION"}})[1], "see repo")


class FrameworksTest(unittest.TestCase):
    def test_table_shows_last_commit_date_and_state(self):
        rows = [("ML", "Old", "o/old", "desc")]
        page = bc.render_frameworks(rows, {"o/old": status("2020-01-01T00:00:00Z")}, TODAY)
        self.assertIn("| desc | 1.5k | MIT | 2020-01-01 | no commits for 2+ years |", page)

    def test_unknown_curated_repo_aborts(self):
        with self.assertRaises(RuntimeError):
            bc.render_frameworks([("ML", "Gone", "o/gone", "d")], {}, TODAY)


class RepoTest(unittest.TestCase):
    def test_repo_url_and_deep_link_give_owner_and_name(self):
        self.assertEqual(bc.github_repo("https://github.com/o/r"), "o/r")
        self.assertEqual(bc.github_repo("https://github.com/o/r.git/"), "o/r")
        self.assertEqual(bc.github_repo("https://github.com/o/r/tree/main/x#y"), "o/r")

    def test_non_repo_urls_give_none(self):
        for url in ("https://github.com/o", "http://example.org/a/b", "https://gist.github.com/o/r"):
            self.assertIsNone(bc.github_repo(url), url)


class AliveTest(unittest.TestCase):
    def test_recent_unarchived_repo_is_alive(self):
        self.assertTrue(bc.alive(status(), TODAY))

    def test_archived_stale_or_missing_repo_is_dead(self):
        self.assertFalse(bc.alive(status(archived=True), TODAY))
        self.assertFalse(bc.alive(status("2024-12-01T00:00:00Z"), TODAY))
        self.assertFalse(bc.alive(None, TODAY))

    def test_empty_repo_is_dead(self):
        self.assertFalse(bc.alive({"isArchived": False, "defaultBranchRef": None}, TODAY))


class RenderTest(unittest.TestCase):
    def test_dead_and_deprecated_are_excluded_and_non_github_is_marked(self):
        statuses = {"o/live": status(), "o/old": status("2020-01-01T00:00:00Z"), "o/dep": status()}
        page, kept = bc.render_catalog(bc.parse(README), statuses, TODAY)
        self.assertEqual(kept, 2)
        self.assertIn("[Live](https://github.com/o/live)", page)
        self.assertIn("[Site](http://example.org) ⚠️", page)
        self.assertNotIn("[Old]", page)
        self.assertNotIn("[Dep]", page)

    def test_source_descriptions_are_not_copied_and_facts_are_shown(self):
        page, _ = bc.render_catalog(bc.parse(README), {"o/live": status()}, TODAY)
        self.assertIn("- [Live](https://github.com/o/live) · ⭐ 1.5k · MIT", page)
        self.assertNotIn("Good lib.", page)
        self.assertNotIn("Not on GitHub.", page)


class ReadmeBlockTest(unittest.TestCase):
    TEXT = "intro\n<!-- x:start -->\nold\n<!-- x:end -->\noutro\n"

    def test_only_the_marked_block_is_replaced(self):
        self.assertEqual(bc.replace_block(self.TEXT, "x", "new \\1\n"),
                         "intro\n<!-- x:start -->\nnew \\1\n<!-- x:end -->\noutro\n")

    def test_missing_marker_aborts_instead_of_losing_text(self):
        for text in ("no markers", "<!-- x:start -->\nonly start"):
            with self.assertRaises(RuntimeError):
                bc.replace_block(text, "x", "new")


class GraphqlTest(unittest.TestCase):
    def test_missing_repo_is_reported_as_none(self):
        body = {
            "data": {"r0": status(), "r1": None},
            "errors": [{"type": "NOT_FOUND", "path": ["r1"]}],
        }
        self.assertEqual(bc.read_batch(["a/b", "c/d"], body), {"a/b": status(), "c/d": None})

    def test_any_other_api_error_aborts_instead_of_marking_repos_dead(self):
        for body in ({"errors": [{"type": "RATE_LIMITED"}]}, {"message": "Bad credentials"}):
            with self.assertRaises(RuntimeError):
                bc.read_batch(["a/b"], body)


if __name__ == "__main__":
    unittest.main()
