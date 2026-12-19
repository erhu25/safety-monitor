from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCANNER = Path(__file__).resolve().parents[1] / "scan_history.py"


class HistoryScanTests(unittest.TestCase):
    def git(self, repo, *args):
        subprocess.run(
            ("git", "-C", str(repo), "-c", "user.name=erhu25",
             "-c", "user.email=erhu25" + "@" + "users.noreply.github.com",
             "-c", "commit.gpgsign=false", *args),
            check=True, capture_output=True,
        )

    def scan(self, repo):
        return subprocess.run((sys.executable, str(SCANNER)), cwd=repo,
                              capture_output=True, text=True)

    def test_clean_commit_can_be_scanned(self):
        with TemporaryDirectory(dir=".runtime") as directory:
            repo = Path(directory)
            self.git(repo, "init", "--template=")
            (repo / "README.md").write_text("Public notes\n", encoding="utf-8")
            self.git(repo, "add", "README.md")
            self.git(repo, "commit", "-m", "Add notes")
            result = self.scan(repo)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("commits=1 historical_paths=1", result.stdout)

    def test_deleted_secret_and_large_artifact_are_detected_in_history(self):
        sample_value = "SYNTHETIC_EXAMPLE_VALUE"
        with TemporaryDirectory(dir=".runtime") as directory:
            repo = Path(directory)
            self.git(repo, "init", "--template=")
            (repo / "evidence").mkdir()
            artifact = repo / "evidence" / "large.mov"
            artifact.write_bytes(b"x" * (2**20 + 1))
            private = repo / "notes.txt"
            private.write_text("password" + f"={sample_value}\n", encoding="utf-8")
            self.git(repo, "add", ".")
            self.git(repo, "commit", "-m", "Add synthetic inputs")
            self.git(repo, "rm", "notes.txt", "evidence/large.mov")
            self.git(repo, "commit", "-m", "Remove synthetic inputs")
            result = self.scan(repo)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("commits=2 historical_paths=2", result.stdout)
            for finding in ("'content': 1", "'path': 1", "'size': 1"):
                self.assertIn(finding, result.stdout)
            self.assertNotIn(sample_value, result.stdout + result.stderr)


def setUpModule():
    global created_scratch
    scratch = Path(".runtime")
    created_scratch = not scratch.exists()
    scratch.mkdir(exist_ok=True)


def tearDownModule():
    if created_scratch:
        Path(".runtime").rmdir()
