"""Run the full, reproducible evaluation and write results/*.json and *.csv.

    python scripts/run_evaluation.py            # offline (extractive) mode
    python scripts/run_evaluation.py --llm      # also uses the LLM set in .env

The evaluation indexes the sample PDFs into a SEPARATE temporary vector store,
so it never touches the documents you uploaded in the app.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import RESULTS_DIR, SAMPLE_PDF_DIR, Settings  # noqa: E402
from src.evaluation_engine import evaluate_pipelines, evaluate_verifier, save_results  # noqa: E402
from src.llm_provider import NoProvider, get_provider  # noqa: E402
from src.system import HaluGuardSystem, memory_mb  # noqa: E402


def write_csv(rows: list[dict], path: Path) -> None:
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="use the LLM provider configured in .env")
    ap.add_argument("--skip-verifier", action="store_true")
    args = ap.parse_args()

    if not list(SAMPLE_PDF_DIR.glob("*.pdf")):
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_pdfs.py")], check=True)

    provider = get_provider() if args.llm else NoProvider()
    if args.llm and not provider.available:
        sys.exit("--llm given but no LLM provider is configured in .env (LLM_PROVIDER=...)")
    settings = Settings()
    t0 = time.perf_counter()
    system = HaluGuardSystem(Path(tempfile.mkdtemp()), provider=provider)
    system.load_sample_documents(settings)
    print(f"Indexed {len(system.store.documents)} sample PDFs ({len(system.store)} chunks). RSS {memory_mb():.0f} MB")

    meta = {"settings": settings.to_dict(), "provider": provider.name, "model": provider.model}

    if not args.skip_verifier:
        ver = evaluate_verifier(system, settings, lambda p, m: print(f"\r  {m}", end=""))
        print()
        save_results("verifier_eval", {**meta, **ver})
        write_csv(ver["rows"], RESULTS_DIR / "verifier_eval.csv")
        for name, m in ver["systems"].items():
            print(f"  {name:12s} accuracy={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}")

    mode = "llm" if args.llm else "offline"
    pipe = evaluate_pipelines(system, settings, use_llm=args.llm,
                              progress=lambda p, m: print(f"\r  {m}      ", end=""))
    print()
    import resource  # ru_maxrss is in bytes on macOS
    pipe["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 0)
    pipe["total_seconds"] = round(time.perf_counter() - t0, 1)
    save_results(f"pipeline_eval_{mode}", {**meta, **pipe})
    write_csv(pipe["rows"], RESULTS_DIR / f"pipeline_eval_{mode}.csv")
    for s in ("baseline", "mitigated"):
        x = pipe["summary"][s]
        print(f"  {s:10s} behaviour-acc={x['behaviour_accuracy']:.3f}  abstentions={x['abstentions']}  "
              f"unsupported-answer-rate={x['unsupported_answer_rate']}  false-abstention-rate={x['false_abstention_rate']}  "
              f"latency={x['avg_latency_s']}s")
    print(f"Done in {pipe['total_seconds']} s, peak RSS {pipe['peak_rss_mb']} MB. Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
