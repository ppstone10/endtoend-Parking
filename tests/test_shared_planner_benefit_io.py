from collections import Counter
import unittest

from experiments.shared_planner_benefit_io import bounded_atomic_writer


class AtomicAdapterTests(unittest.TestCase):
    def test_transient_permission_error_retries_same_payload(self):
        calls, waits, failures = [], [], Counter()
        payload = {"completed": 1125}
        def original(path, value):
            calls.append((path, value))
            if len(calls) < 3:
                raise PermissionError("sharing violation")
            return "written"
        writer = bounded_atomic_writer(original, sleep=waits.append, failures=failures)
        self.assertEqual(writer("progress.json", payload), "written")
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(value is payload for _, value in calls))
        self.assertEqual(len(waits), 2)
        self.assertEqual(failures["progress.json"], 2)

    def test_permanent_denial_remains_a_failure(self):
        calls = []
        def original(path, value):
            calls.append(path)
            raise PermissionError("persistent denial")
        writer = bounded_atomic_writer(original, attempts=3, sleep=lambda _: None)
        with self.assertRaises(PermissionError):
            writer("progress.json", {})
        self.assertEqual(len(calls), 3)

    def test_other_failures_are_not_hidden(self):
        def original(path, value):
            raise ValueError("invalid JSON payload")
        writer = bounded_atomic_writer(original, sleep=lambda _: self.fail("must not retry"))
        with self.assertRaises(ValueError):
            writer("progress.json", {})


if __name__ == "__main__":
    unittest.main()
