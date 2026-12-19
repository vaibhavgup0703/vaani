"""No real client in Git.

Every tenant folder that Git ignores (see .gitignore) is a private client, and no file Git tracks may
name one: not its id, its business name or its town. Runs where the private folders exist (your PC);
skips on GitHub, where there are none.
"""
import json
import subprocess
import unittest

from vaani.settings import ROOT


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def private_names() -> set[str]:
    """The id (also with spaces), business name and town of every tenant that Git ignores."""
    names = set()
    for config in sorted((ROOT / "tenants").glob("*/config.json")):
        if _git("check-ignore", "-q", config.as_posix()).returncode != 0:
            continue                                    # shared with Git: vaani, demo_wires
        business = json.loads(config.read_text(encoding="utf-8")).get("business", {})
        tenant = config.parent.name
        names |= {tenant, tenant.replace("_", " "), business.get("name", ""), business.get("location", "")}
    return {n for n in names if len(n) >= 3}


class NoClientInGit(unittest.TestCase):
    def test_no_tracked_file_names_a_private_client(self):
        if _git("rev-parse", "--is-inside-work-tree").returncode != 0:
            self.skipTest("not a Git folder")
        names = private_names()
        if not names:
            self.skipTest("no private tenant on this machine")
        for name in names:
            found = _git("grep", "-l", "-i", "-F", "-e", name).stdout.split()
            self.assertEqual(found, [], "a file Git tracks names a private client")
