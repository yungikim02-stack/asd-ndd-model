"""Route/status regression checks; fixtures never import or run research models."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "00_model.py"
SPEC = importlib.util.spec_from_file_location("model_stage_cli", SCRIPT)
model = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model)


class StageCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.version = self.root / "Model_development/v0"
        (self.version / "scripts").mkdir(parents=True)
        (self.version / "configs").mkdir()
        self.target = self.version / "scripts/example.py"
        self.target.write_text("import json, os, sys\nfrom pathlib import Path\n"
                               "Path('observed.json').write_text(json.dumps({'argv':sys.argv[1:], 'cwd':os.getcwd()}))\n")
        (self.version / "configs/example.json").write_text(json.dumps({"primary_seed": 7}))
        env = self.root / ".envs/gnn/bin"
        env.mkdir(parents=True)
        (env / "python").symlink_to(sys.executable)
        self.catalog = {"schema_version": 1, "versions": {
            "v0": {"workflows": {"example": {
                "description": "Fixture", "config": "configs/example.json",
                "stages": {"train": {"default": {
                    "script": "scripts/example.py", "description": "Fixture command",
                    "args": ["--root", "{version_root}", "--seed", "{primary_seed}"]}}},
                "status": [{"name": "worker", "path": "reports/status.json"},
                           {"name": "pending", "path": "reports/missing.json"}]}}},
            "v1": {"workflows": {}}, "v2": {"workflows": {}}, "v3": {"workflows": {}}}}
        self.catalog_path = self.root / "stages.json"
        self.save_catalog()

    def save_catalog(self):
        self.catalog_path.write_text(json.dumps(self.catalog))

    def main(self, *argv):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as error:
            result = model.main(list(argv), project_root=self.root, catalog_path=self.catalog_path)
        return result, out.getvalue(), error.getvalue()

    def select(self, command="run"):
        return [command, "--version", "v0", "--workflow", "example", "--stage", "02"]

    def test_no_command_and_each_help_never_start_processes(self):
        with patch.object(model.subprocess, "run") as launch:
            self.assertEqual(self.main()[0], 0)
            for command in ("list", "show", "run", "status"):
                with self.assertRaises(SystemExit) as stop:
                    self.main(command, "--help")
                self.assertEqual(stop.exception.code, 0)
            launch.assert_not_called()

    def test_list_displays_stage_numbers(self):
        self.assertIn("02_train", self.main("list", "--version", "v0")[1])

    def test_status_numeric_aliases_are_read_only_and_select_the_same_workflow(self):
        with patch.object(model.subprocess, "run") as launch:
            for alias in ("status", "00_status", "00"):
                result = self.main(alias, "--version", "v0", "--workflow", "example", "--json")
                value = json.loads(result[1])
                self.assertTrue(value["read_only"])
                self.assertEqual(value["workflows"][0]["workflow"], "example")
            launch.assert_not_called()

    def test_numeric_and_named_aliases_keep_canonical_script_and_environment(self):
        for stage in ("train", "02", "02_train"):
            result = model.command_for(self.catalog, self.root, "v0", "example", stage)
            self.assertEqual(result["stage"], "train")
            self.assertEqual(result["cwd"], str(self.version))
            self.assertEqual(result["argv"][:3], [str(self.root / ".envs/gnn/bin/python"), "-u", str(self.target)])
            self.assertEqual(result["argv"][-2:], ["--seed", "7"])

    def test_dry_run_and_show_never_dispatch(self):
        with patch.object(model.subprocess, "run") as launch:
            result = self.main(*self.select(), "--dry-run", "--json", "--", "--device", "cpu")
            plan = json.loads(result[1])
            self.assertEqual(plan["argv"][-2:], ["--device", "cpu"])
            self.assertEqual(self.main(*self.select("show"))[0], 0)
            launch.assert_not_called()
        self.assertFalse((self.version / "observed.json").exists())

    def test_dispatch_preserves_literal_passthrough_and_version_cwd(self):
        literal = "a b $(no_shell) `no_shell`"
        self.assertEqual(self.main(*self.select(), "--", "--label", literal)[0], 0)
        observed = json.loads((self.version / "observed.json").read_text())
        self.assertEqual(observed["argv"][-2:], ["--label", literal])
        self.assertEqual(observed["cwd"], str(self.version))

    def test_numbered_implementation_and_legacy_alias_dispatch_the_same_file(self):
        numbered = self.target.with_name("02_01_example.py")
        self.target.rename(numbered)
        self.target.symlink_to(numbered.name)
        task = self.catalog["versions"]["v0"]["workflows"]["example"]["stages"]["train"]["default"]
        task["script"] = "scripts/02_01_example.py"
        self.save_catalog()
        self.assertTrue(self.target.samefile(numbered))
        self.assertEqual(self.main(*self.select(), "--", "--label", "numbered")[0], 0)
        observed = json.loads((self.version / "observed.json").read_text())
        self.assertEqual(observed["argv"][-2:], ["--label", "numbered"])
        self.assertEqual(observed["cwd"], str(self.version))
        task["script"] = "scripts/example.py"
        self.save_catalog()
        self.assertEqual(self.main(*self.select(), "--", "--label", "legacy")[0], 0)
        observed = json.loads((self.version / "observed.json").read_text())
        self.assertEqual(observed["argv"][-2:], ["--label", "legacy"])

    def test_unsupported_version_workflow_pair_is_rejected_before_dispatch(self):
        with patch.object(model.subprocess, "run") as launch:
            with self.assertRaises(ValueError):
                model.command_for(self.catalog, self.root, "v1", "example", "train")
            with self.assertRaises(ValueError):
                model.command_for(self.catalog, self.root, "../v0", "example", "train")
            launch.assert_not_called()

    def test_v3_routes_to_its_own_script_and_status_stays_read_only(self):
        target = self.root / "Model_development/v3/scripts/02_01_no_gnn.py"
        target.parent.mkdir(parents=True)
        target.write_text("raise RuntimeError('dry-run must not execute this')\n")
        self.catalog["versions"]["v3"]["workflows"]["no_gnn_prior"] = {
            "description": "v1 without graph message passing", "stages": {
                "train": {"default": {"script": "scripts/02_01_no_gnn.py",
                    "description": "v3 fixture", "args": []}}}, "status": []}
        self.save_catalog()
        with patch.object(model.subprocess, "run") as launch:
            result, output, _ = self.main("run", "--version", "v3", "--workflow",
                "no_gnn_prior", "--stage", "02", "--dry-run", "--json")
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output)["argv"][-1], str(target))
            self.assertEqual(self.main("status", "--version", "v3", "--json")[0], 0)
            launch.assert_not_called()

    def test_v4_routes_detached_training_and_reads_progress_without_launch(self):
        target = self.root / "Model_development/v4/scripts/02_01_run_disease_views.py"
        target.parent.mkdir(parents=True)
        target.write_text("raise RuntimeError('dry-run must not execute this')\n")
        reports = target.parent.parent / "reports/disease_text_views_20261202"
        reports.mkdir(parents=True)
        (reports / "status.json").write_text(json.dumps({
            "stage": "E2_training", "arm": "definition", "completed_runs": 4,
            "total_runs": 24, "ETA_KST": "2026-12-02T12:00:00+09:00"}))
        self.catalog["versions"]["v4"] = {"workflows": {"disease_text_views": {
            "description": "v4 text views", "stages": {
                "train": {"default": {"script": "scripts/02_01_run_disease_views.py",
                    "description": "v4 fixture", "args": ["--detach"]}}},
            "status": [{"name": "worker", "path": "reports/disease_text_views_20261202/status.json"}]}}}
        self.save_catalog()
        with patch.object(model.subprocess, "run") as launch:
            result, output, _ = self.main("run", "--version", "v4", "--workflow",
                "disease_text_views", "--stage", "02", "--dry-run", "--json")
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output)["argv"][-2:], [str(target), "--detach"])
            result, output, _ = self.main("status", "--version", "v4",
                "--workflow", "disease_text_views", "--json")
            self.assertEqual(result, 0)
            facts = json.loads(output)["workflows"][0]["records"][0]["facts"]
            self.assertEqual(facts["completed_runs"], 4)
            self.assertEqual(facts["total_runs"], 24)
            self.assertEqual(facts["arm"], "definition")
            launch.assert_not_called()

    def test_catalogue_cannot_route_to_a_different_version(self):
        task = self.catalog["versions"]["v0"]["workflows"]["example"]["stages"]["train"]["default"]
        task["script"] = "../v1/scripts/example.py"
        with self.assertRaisesRegex(ValueError, "canonical script"):
            model.command_for(self.catalog, self.root, "v0", "example", "train")

    def test_incomplete_stages_are_not_implicitly_run(self):
        tasks = self.catalog["versions"]["v0"]["workflows"]["example"]["stages"]["train"]
        tasks["default"]["script"] = None
        with self.assertRaises(ValueError):
            model.command_for(self.catalog, self.root, "v0", "example", "train")

    def test_required_passthrough_arguments_are_enforced_on_execution(self):
        self.catalog["versions"]["v0"]["workflows"]["example"]["stages"]["train"]["default"]["required_passthrough"] = ["--fold"]
        self.save_catalog()
        with patch.object(model.subprocess, "run") as launch:
            with self.assertRaises(SystemExit) as stop:
                self.main(*self.select())
            self.assertEqual(stop.exception.code, 2)
            launch.assert_not_called()
        self.assertEqual(self.main(*self.select(), "--", "--fold=fold_1")[0], 0)

    def test_status_reads_existing_records_without_writes_or_model_launches(self):
        reports = self.version / "reports"
        reports.mkdir()
        path = reports / "status.json"
        path.write_text(json.dumps({"status": "running", "stage": "encoding", "pid": 98765,
                                    "detail": {"processed_cells": 10, "total_cells": 20}}))
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        with patch.object(model.subprocess, "run") as launch:
            result = model.status_snapshot(self.catalog, self.root, "v0", "example", proc_root=self.root / "proc")
            launch.assert_not_called()
        records = result["workflows"][0]["records"]
        self.assertEqual(records[0]["facts"]["processed_cells"], 10)
        self.assertEqual(records[0]["processes"][0]["reason"], "not_running")
        self.assertEqual(records[1]["read_status"], "missing")
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()})

    def test_pid_reuse_is_not_reported_as_an_active_model(self):
        proc = self.root / "proc/42"
        proc.mkdir(parents=True)
        (proc / "cmdline").write_bytes(b"/usr/bin/python3\0unrelated.py\0")
        (proc / "stat").write_text("42 (python3) S " + "0 " * 24)
        value = model.process_record(42, self.version, self.root / "proc")
        self.assertFalse(value["active"])
        self.assertFalse(value["identity_matches"])


if __name__ == "__main__":
    unittest.main()
