"""Build a deterministic CodaLab upload from the verified frozen graph replay."""

import argparse
import hashlib
import json
import runpy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .data import LOCAL, load
from .report import official_executor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-local", action="store_true")
    args = parser.parse_args()
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        raise RuntimeError("Run only on EC2")
    queries, _ = load("test")
    source = LOCAL / "consensus-graph-programs.json"
    data = json.loads(source.read_bytes())
    if len(data) != 1147 or [r["id"] for r in data] != [q[0] for q in queries]:
        raise ValueError("Expected the complete ordered test split")
    for row in data:
        tokens = row["predicted"]
        if (
            set(row) != {"id", "predicted"}
            or not isinstance(tokens, list)
            or tokens[-1:] != ["EOF"]
            or not all(isinstance(t, str) for t in tokens)
        ):
            raise ValueError("Invalid submission entry")
    official_executor()  # Verify the upstream script digest before invoking its full scorer.
    evaluate = runpy.run_path(str(LOCAL / "finqa_evaluate.py"))["evaluate_result"]
    with redirect_stdout(StringIO()):
        execution, program = evaluate(str(source), str(LOCAL / "test.json"))
    directory = LOCAL if args.from_local else Path("docs")
    metrics = json.loads((directory / "consensus-report.json").read_text())["systems"][
        "graph"
    ]
    if metrics["n"] != len(data) or execution != metrics["correct"] / len(data):
        raise ValueError("Score differs from verified graph report")
    target = LOCAL / ("submission-live.zip" if args.from_local else "submission.zip")
    payload = json.dumps(data, separators=(",", ":")).encode()
    with ZipFile(target, "w") as archive:
        archive.writestr(
            ZipInfo("predictions.json"), payload, compress_type=ZIP_DEFLATED
        )
    with ZipFile(target) as archive:
        if (
            archive.namelist() != ["predictions.json"]
            or archive.read("predictions.json") != payload
        ):
            raise ValueError("Submission ZIP did not round trip")
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())
    print(f"Execution: {execution:.2%}; program: {program:.2%}")


if __name__ == "__main__":
    main()
