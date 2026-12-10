"""Routing checks that never start download/QC/integration workers."""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/data.py"
SPEC = importlib.util.spec_from_file_location("data_stage_entrypoint", SCRIPT)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class DataStageEntrypointTests(unittest.TestCase):
    def test_every_catalog_action_resolves_to_existing_implementation(self):
        for stage, actions in cli.ACTIONS.items():
            for action in actions:
                with self.subTest(stage=stage, action=action):
                    worker_args = [] if actions[action][0] in cli.FIXED_WORKERS else ["--test-literal", "a b"]
                    command = cli.command_for(stage, action, worker_args)
                    if worker_args:
                        self.assertEqual(command[-2:], worker_args)
                    self.assertEqual(Path(command[2]).parent, cli.SCRIPTS)
                    self.assertEqual(command[0], str(cli.PYTHON))

    def test_dry_run_preserves_worker_flags_and_does_not_execute(self):
        with patch.object(cli.subprocess, "call") as execute, contextlib.redirect_stdout(io.StringIO()) as output:
            result = cli.main(["qc", "h5ad", "--dry-run", "--", "--status", "output file.json"])
        self.assertEqual(result, 0)
        execute.assert_not_called()
        self.assertIn("'output file.json'", output.getvalue())

    def test_explicit_action_selects_data_env_and_workspace(self):
        with patch.object(cli.subprocess, "call", return_value=7) as execute, contextlib.redirect_stdout(io.StringIO()):
            result = cli.main(["qc", "h5ad", "--", "--help"])
        self.assertEqual(result, 7)
        execute.assert_called_once_with(cli.command_for("qc", "h5ad", ["--help"]), cwd=cli.WORKSPACE)

    def test_numbered_stage_names_and_numbers_select_same_action(self):
        for stage in ("03_qc", "03"):
            with self.subTest(stage=stage), patch.object(cli.subprocess, "call") as execute:
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cli.main([stage, "h5ad", "--dry-run"]), 0)
                execute.assert_not_called()
                self.assertIn("qc_h5ad_sources.py", output.getvalue())

    def test_missing_or_invalid_action_cannot_start_worker(self):
        for argv in (["qc"], ["qc", "../../bad"], ["status", "--", "--run"],
                     ["qc", "validate-counts", "--", "--help"]):
            with self.subTest(argv=argv), patch.object(cli.subprocess, "call") as execute:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main(argv)
                execute.assert_not_called()

    def test_status_reads_records_without_touching_data_or_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "reports").mkdir()
            record = root / "reports/integration_manifest.json"
            record.write_text('{"status":"complete","complete":true,"detail":[1]}')
            before = record.read_bytes()
            with patch.object(cli, "DATA_ROOT", root):
                summary = cli.status_summary()
            self.assertTrue(summary["read_only"])
            self.assertTrue(summary["records"]["integration"]["values"]["complete"])
            self.assertNotIn("detail", summary["records"]["integration"]["values"])
            self.assertIn("error", summary["records"]["h5ad_qc"])
            self.assertEqual(record.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
