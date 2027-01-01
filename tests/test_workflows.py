import re
import unittest
from pathlib import Path

import yaml

WORKFLOW_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"

CRON_FIELD = re.compile(r"^(\*|\d+(-\d+)?)(/\d+)?(,(\*|\d+(-\d+)?)(/\d+)?)*$")


def load_workflow(path):
    with path.open() as handle:
        return yaml.safe_load(handle)


def triggers_of(workflow):
    # YAML 1.1 (PyYAML) reads the bare key `on` as the boolean True; GitHub reads it as "on"
    return workflow.get("on", workflow.get(True))


def cron_expressions(workflow):
    triggers = triggers_of(workflow) or {}
    if not isinstance(triggers, dict):
        return []
    return [entry["cron"] for entry in triggers.get("schedule") or []]


def parse_cron(expression):
    minute, hour, day_of_month, month, day_of_week = expression.split()
    return {"minute": minute, "hour": hour, "dom": day_of_month, "month": month, "dow": day_of_week}


class TestEveryWorkflowIsValid(unittest.TestCase):
    """GitHub silently stops running a workflow whose file does not parse —
    daily_picks_cron.yml was in that state from 2026-07-15 until this test
    was added, with no failure visible anywhere a scheduled run would show it."""

    def setUp(self):
        self.paths = sorted(WORKFLOW_DIR.glob("*.yml")) + sorted(WORKFLOW_DIR.glob("*.yaml"))

    def test_workflow_directory_is_not_empty(self):
        self.assertTrue(self.paths, f"no workflow files found under {WORKFLOW_DIR}")

    def test_every_workflow_parses_as_a_mapping(self):
        for path in self.paths:
            with self.subTest(workflow=path.name):
                try:
                    workflow = load_workflow(path)
                except yaml.YAMLError as error:
                    self.fail(f"{path.name} is not valid YAML, so GitHub will never run it:\n{error}")
                self.assertIsInstance(workflow, dict, f"{path.name} must be a YAML mapping")

    def test_every_workflow_has_a_name_triggers_and_jobs(self):
        for path in self.paths:
            with self.subTest(workflow=path.name):
                workflow = load_workflow(path)
                self.assertIsInstance(workflow.get("name"), str, f"{path.name} has no name")
                self.assertTrue(triggers_of(workflow), f"{path.name} has no `on:` triggers")
                jobs = workflow.get("jobs")
                self.assertIsInstance(jobs, dict, f"{path.name} has no jobs")
                for job_id, job in jobs.items():
                    self.assertIn("runs-on", job, f"{path.name}: job {job_id} has no runs-on")
                    self.assertTrue(job.get("steps"), f"{path.name}: job {job_id} has no steps")

    def test_every_schedule_is_a_five_field_cron(self):
        for path in self.paths:
            for expression in cron_expressions(load_workflow(path)):
                with self.subTest(workflow=path.name, cron=expression):
                    fields = expression.split()
                    self.assertEqual(len(fields), 5, f"{path.name}: '{expression}' is not 5 fields")
                    for field in fields:
                        self.assertRegex(field, CRON_FIELD, f"{path.name}: bad cron field '{field}'")


class TestDailyPicksSchedule(unittest.TestCase):
    def setUp(self):
        self.daily_picks = load_workflow(WORKFLOW_DIR / "daily_picks_cron.yml")
        self.factor_scoring = load_workflow(WORKFLOW_DIR / "factor_scoring_cron.yml")

    def test_runs_on_a_weekday_schedule_and_can_still_be_triggered_manually(self):
        triggers = triggers_of(self.daily_picks)

        self.assertIn("workflow_dispatch", triggers)
        self.assertEqual(cron_expressions(self.daily_picks), ["30 23 * * 1-5"])

    def test_runs_after_factor_scoring_on_the_same_days(self):
        # Stage 3 reads the factor scores written earlier the same evening; running first would rank stale scores
        [picks] = [parse_cron(c) for c in cron_expressions(self.daily_picks)]
        [scoring] = [parse_cron(c) for c in cron_expressions(self.factor_scoring)]

        self.assertEqual(picks["dow"], scoring["dow"])
        picks_minutes = int(picks["hour"]) * 60 + int(picks["minute"])
        scoring_minutes = int(scoring["hour"]) * 60 + int(scoring["minute"])
        self.assertGreater(picks_minutes, scoring_minutes)


if __name__ == "__main__":
    unittest.main()
