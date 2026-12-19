"""Generate inputs or grade a Pi coding task; never import or execute the candidate."""
import argparse
import json
import math
from pathlib import Path


def example():
    # Keep the first two fields positional; mirror the lab's worker log shape.
    for i in range(600):
        yield (f"2026-12-14T10:{i // 60:02}:{i % 60:02}Z worker-{i % 7} req_id={i:05} "
               f"latency_ms={12 + i * 17 % 180} status={'RETRY' if not i % 23 else 'OK'} "
               f"module=sync_engine batch={4 + i % 12} bytes={1024 + i * 97 % 8192}")


def holdout():
    def event(worker, tail):
        return f"2026-12-14T10:01:00Z worker-{worker} {tail}"

    yield ""
    yield event(4, "req_id=a latency_ms=1")  # missing status must not consume this ID
    yield event(4, "req_id=a status=OK latency_ms=0")
    yield event(4, "req_id=a status=RETRY latency_ms=999")
    yield event(5, "extra=aa latency_ms=45 status=RETRY req_id=a")
    yield event(7, "latency_ms=-1 status=OK req_id=bad")
    yield event(7, "latency_ms=1 status=UNKNOWN req_id=bad")
    yield event(7, "latency_ms=none status=OK req_id=bad")
    yield event(7, "latency_ms=34 status=OK")
    for i in reversed(range(1, 21)):
        yield event(6, f"req_id=b{i} status={'RETRY' if i <= 7 else 'OK'} latency_ms={i if i < 20 else 999}")


def expected(case):
    if case == "holdout":
        return {"worker-4": (1, 0, 0), "worker-5": (1, 45, 1), "worker-6": (20, 19, 7 / 20)}
    result = {}
    for worker in range(7):
        indices = range(worker, 600, 7)
        latency = sorted(12 + i * 17 % 180 for i in indices)
        count = len(indices)
        result[f"worker-{worker}"] = (count, latency[(95 * count - 1) // 100],
                                     sum(i % 23 == 0 for i in indices) / count)
    return result


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def grade(case, text):
    got = json.loads(text, object_pairs_hook=unique_object)
    want = expected(case)
    if not isinstance(got, dict) or got.keys() != want.keys():
        raise ValueError("unexpected worker set")
    for worker, (count, p95, ratio) in want.items():
        row = got[worker]
        if not isinstance(row, dict) or row.keys() != {"count", "p95_ms", "retry_share"}:
            raise ValueError(f"{worker}: invalid fields")
        for field, value in (("count", count), ("p95_ms", p95)):
            if type(row[field]) is not int or row[field] != value:
                raise ValueError(f"{worker}: incorrect {field}")
        share = row["retry_share"]
        if type(share) not in (int, float) or not 0 <= share <= 1 or not math.isclose(share, ratio, abs_tol=1e-6):
            raise ValueError(f"{worker}: incorrect retry_share")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["sample", "holdout"])
    parser.add_argument("--check", type=Path, help="grade this UTF-8 output instead of printing the input")
    args = parser.parse_args()
    if args.check is None:
        for line in (example if args.case == "sample" else holdout)():
            print(line)
        return
    try:
        grade(args.case, args.check.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(1, f"FAIL {args.case}: {error}\n")
    print(f"PASS {args.case}")


if __name__ == "__main__":
    main()
