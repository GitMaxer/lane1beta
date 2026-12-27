from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.autonomy.analysis import (
    AutonomyAnalysisError,
    DATASET_MANIFEST_FORMAT,
    _compile_python_sources,
    _dataset_manifest,
    _source_digest,
    build_report,
    validate_output_directory,
    write_report,
)
from tools.autonomy.cli import main


class AutonomousAnalysisTests(unittest.TestCase):
    def _repository(self, root: Path) -> Path:
        root.mkdir()
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "Autonomy Test"], check=True)
        (root / "ziwago").mkdir()
        (root / "tests").mkdir()
        (root / "ziwago" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "tests" / "test_module.py").write_text("def test_value():\n    assert True\n", encoding="utf-8")
        (root / "README.md").write_text("readme\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "initial",
                "-m",
                "Co-authored-by: copilot-swe-agent[bot] <198982749+Copilot@users.noreply.github.com>",
            ],
            check=True,
        )
        return root

    def test_report_is_read_only_and_marks_unrun_native_gates_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = self._repository(base / "repo")
            before = _source_digest(root, [Path("ziwago/module.py"), Path("tests/test_module.py")])
            report = build_report(root)
            after = _source_digest(root, [Path("ziwago/module.py"), Path("tests/test_module.py")])

            self.assertEqual(report["format"], "ziwago.autonomy-analysis-report.v1")
            self.assertEqual(report["status"], "INCONCLUSIVE")
            self.assertEqual(report["static_python_compile"]["status"], "PASS")
            self.assertEqual(report["static_python_compile"]["files_checked"], 2)
            self.assertEqual(report["tests"]["modules_available"], 1)
            self.assertEqual(report["tests"]["execution"], "NOT_RUN")
            self.assertEqual(report["native_acceptance"]["status"], "NOT_RUN")
            self.assertEqual(report["recommendations"][0]["priority"], 1)
            self.assertIn(
                "runtime_profile_not_run",
                {item["id"] for item in report["recommendations"]},
            )
            self.assertFalse(report["outputs"]["checkpoint_written"])
            self.assertEqual(before, after)
            self.assertEqual(
                subprocess.run(
                    ["git", "-C", str(root), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout,
                "",
            )

    def test_report_includes_untracked_active_python_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = self._repository(Path(temp) / "repo")
            (root / "ziwago" / "candidate.py").write_text("VALUE = 2\n", encoding="utf-8")

            report = build_report(root)

            self.assertTrue(report["repository"]["dirty"])
            self.assertEqual(report["static_python_compile"]["files_checked"], 3)
            self.assertEqual(report["static_python_compile"]["status"], "PASS")

    def test_source_symlinks_are_rejected_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = self._repository(Path(temp) / "repo")
            protected = root / "data"
            protected.mkdir()
            secret = protected / "private.py"
            secret.write_text("PRIVATE = True\n", encoding="utf-8")
            (root / "ziwago" / "linked.py").symlink_to(secret)

            with self.assertRaisesRegex(AutonomyAnalysisError, "symlinked source"):
                build_report(root)

    def test_dataset_manifest_reports_overlap_counts_without_exposing_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "format": DATASET_MANIFEST_FORMAT,
                        "splits": {
                            "train": ["private-train-id"],
                            "dev": ["private-dev-id", "private-train-id"],
                            "reserve": ["private-reserve-id"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            result = _dataset_manifest(path)

            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["overlap_counts"]["train_dev"], 1)
            self.assertNotIn("private-train-id", json.dumps(result))
            self.assertFalse(result["raw_records_copied"])

    def test_disjoint_dataset_manifest_passes_without_exposing_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(
                json.dumps({
                    "format": DATASET_MANIFEST_FORMAT,
                    "splits": {
                        "train": ["private-train-id"],
                        "dev": ["private-dev-id"],
                        "reserve": ["private-reserve-id"],
                    },
                }),
                encoding="utf-8",
            )
            original = path.read_bytes()
            result = _dataset_manifest(path)

            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["split_counts"]["train"], 1)
            self.assertNotIn("private-train-id", json.dumps(result))
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_escape_warning_is_a_compile_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bad_escape.py").write_text('PATH = "D:\\Ziwago"\n', encoding="utf-8")

            result = _compile_python_sources(root, [Path("bad_escape.py")])

            self.assertEqual(result["status"], "FAIL")
            self.assertIn(
                result["failures"][0]["error_type"],
                {"SyntaxWarning", "DeprecationWarning", "SyntaxError"},
            )
            self.assertIn("invalid escape sequence", result["failures"][0]["message"])

    def test_output_must_be_new_and_outside_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = self._repository(base / "repo")
            with self.assertRaises(AutonomyAnalysisError):
                validate_output_directory(root, root / "report")
            with self.assertRaises(AutonomyAnalysisError):
                validate_output_directory(root, base / "Produce" / "report")
            output = base / "run-output"
            output.mkdir()
            with self.assertRaises(AutonomyAnalysisError):
                write_report(root, output, {"status": "PASS"})

    def test_write_report_creates_only_a_new_report_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = self._repository(base / "repo")
            output = base / "report-run"
            report = {"format": "test", "status": "INCONCLUSIVE"}

            written = write_report(root, output, report)

            self.assertEqual(written, output / "report.json")
            self.assertEqual(list(output.iterdir()), [written])
            self.assertEqual(json.loads(written.read_text(encoding="utf-8")), report)

    def test_cli_distinguishes_inconclusive_from_execution_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = self._repository(base / "repo")

            result = main(["--repo", str(root), "--output", str(base / "report-run")])

            self.assertEqual(result, 3)

    def test_missing_and_duplicate_manifest_ids_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "format": DATASET_MANIFEST_FORMAT,
                        "splits": {
                            "train": ["same", "same"],
                            "dev": [],
                            "reserve": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AutonomyAnalysisError, "duplicate"):
                _dataset_manifest(path)

    def test_missing_manifest_is_a_bounded_cli_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = self._repository(base / "repo")
            result = main(
                [
                    "--repo",
                    str(root),
                    "--dataset-manifest",
                    str(base / "missing.json"),
                    "--output",
                    str(base / "report-run"),
                ]
            )

            self.assertEqual(result, 2)
            self.assertFalse((base / "report-run").exists())


if __name__ == "__main__":
    unittest.main()
