"""Snapshot an event database and its completed observations for offline recovery."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .contract import require
from .models import sha256


def artifacts(db):
    for (details,) in db.execute("SELECT details FROM analyses WHERE status='complete'"):
        record = json.loads(details)
        run = Path(record["run"])
        require(len(run.parts) == 3 and run.parts[0] == "runs" and ".." not in run.parts,
                "invalid run path")
        yield run / "observations.json"
        if "gap_fill" in record:
            yield run / "filled.json"


def snapshot(source, destination, restore=False):
    source, destination = source.resolve(), destination.resolve()
    require(not destination.exists(), "destination already exists")
    database = Path("event.sqlite")
    require((source / database).is_file(), "missing event database")
    expected = None
    if restore:
        expected = json.loads((source / "checksums.json").read_bytes())
        require(sha256(source / database) == expected[database.name], "corrupt database")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "event"
        staging.mkdir()
        checksums = {}
        with closing(sqlite3.connect((source / database).as_uri() + "?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(staging / database)) as dst:
            src.backup(dst)
            require(dst.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                    "database integrity failure")
            require(dst.execute("SELECT 1 FROM workspace WHERE id=1").fetchone(),
                    "no workspace snapshot")
            for path in artifacts(dst):
                require((source / path).resolve().is_relative_to(source), "external run path")
                target = staging / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / path, target)
                checksum = sha256(target)
                if restore:
                    require(expected.get(path.as_posix()) == checksum, "corrupt observations")
                checksums[path.as_posix()] = checksum
            if restore:
                with dst:
                    dst.execute("UPDATE analyses SET expires=0,token=NULL WHERE status='running'")
        if not restore:
            checksums[database.name] = sha256(staging / database)
            (staging / "checksums.json").write_text(json.dumps(checksums, sort_keys=True))
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    snapshot(args.source, args.destination, args.restore)
