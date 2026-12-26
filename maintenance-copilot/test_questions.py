"""Run 10 test questions and save the results to sample_outputs.md."""
from config import BASE_DIR
from pipeline import ask
from vector_store import build_index

# (question, expected source file, or None if it should be refused)
TESTS = [
    ("How do I inspect a conveyor belt?", "conveyor_manual.txt"),
    ("What causes unusual conveyor belt vibration?", "troubleshooting.txt"),
    ("How often should conveyor rollers be inspected?", "preventive_maintenance_schedule.txt"),
    ("What should I do before repairs?", "machine_safety.txt"),
    ("Why is the electric motor overheating?", "troubleshooting.txt"),
    ("How do I adjust the belt tension?", "conveyor_manual.txt"),
    ("How do I start a centrifugal pump?", "operating_procedures.txt"),
    ("My pump is giving low flow. What should I check?", "troubleshooting.txt"),
    ("What is the recommended procedure for sensor calibration?", None),
    ("Who invented the telephone?", None),
]


def main():
    build_index()
    report, passed = ["# Sample outputs\n"], 0
    for question, expected in TESTS:
        r = ask(question)
        sources = [c["source"] for c in r["chunks"]]
        if expected is None:
            ok = r["status"] == "refused"
        else:
            ok = r["status"] == "answered" and expected in sources
        passed += ok
        best = max((c["score"] for c in r["chunks"]), default=0)
        print(f"{'PASS' if ok else 'FAIL'}  best={best:.2f}  {r['status']:8}  {question}")
        report.append(f"## {question}\n\n**Status:** {r['status']} | **Test:** {'pass' if ok else 'fail'}\n\n"
                      f"{r['answer']}\n\n**Retrieved:** " +
                      ", ".join(f"{c['source']} ({c['score']})" for c in r["chunks"]) + "\n")
    print(f"\n{passed}/{len(TESTS)} passed")
    (BASE_DIR / "sample_outputs.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
