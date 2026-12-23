"""Offline page rendering tests. All inputs are dummy records."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from review import write_review


def fixture(group_id="dummy"):
    return dict(
        group_id=group_id, fingerprint="review-version-" + group_id,
        question="Q & 1 < 2?", correct_answer="key", split="train",
        verification={"math_valid": True, "notes": "automated notes"},
        pair_check={"notes": "unused private information"},
        rows=[
            dict(group_id=group_id, variant=v, question="Q & 1 < 2?",
                 student_wrong_answer="wrong", student_reasoning="work " + v,
                 teacher_diagnosis="diagnosis " + v, teacher_response="hint " + v)
            for v in ("A", "A′", "B", "B′")
        ],
    )


def render(groups):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "nested" / "review.html"
        write_review(path, groups)
        page = path.read_text(encoding="utf-8")
    _, raw = page.split('<script type="application/json" id="groups">')
    return page, json.loads(raw.split("</script>")[0])


class ReviewTests(unittest.TestCase):
    def test_review_fields_and_order(self):
        page, items = render([fixture(), fixture("other")])
        self.assertEqual([g["group_id"] for g in items], ["dummy", "other"])
        self.assertEqual(items[1]["fingerprint"], "review-version-other")
        self.assertEqual(items[0]["notes"], "automated notes")
        self.assertEqual([r["variant"] for r in items[0]["rows"]], ["A", "A′", "B", "B′"])
        self.assertEqual(items[0]["rows"][3]["teacher_response"], "hint B′")
        self.assertNotIn("unused private information", page)
        self.assertIn('id="answer" hidden', page)
        self.assertIn('class="target" hidden', page)
        self.assertEqual(page.count('type="checkbox"'), 4)
        self.assertIn('id="approve" class="primary" disabled', page)

    def test_untrusted_work_stays_plain_text(self):
        dangerous = '</ScRiPt><script>alert(1)</script><!--"&\n\u2028π'
        group = fixture(dangerous)
        group["question"] = group["verification"]["notes"] = dangerous
        group["rows"][0]["teacher_response"] = dangerous
        page, items = render([group])
        self.assertEqual(page.lower().count("</script>"), 2)
        self.assertNotIn("<!--", page)
        self.assertNotIn("innerHTML", page)
        self.assertEqual(items[0]["question"], dangerous)
        self.assertEqual(items[0]["rows"][0]["teacher_response"], dangerous)
        self.assertEqual(items[0]["notes"], dangerous)
        self.assertEqual(items[0]["group_id"], dangerous)

    def test_empty_queue_and_offline_policy(self):
        page, items = render([])
        self.assertEqual(items, [])
        self.assertIn("nothing to review", page)
        self.assertIn('id="save" disabled', page)
        self.assertIn("default-src 'none'", page)
        self.assertNotIn(" src=", page)
        self.assertNotIn("fetch(", page)
