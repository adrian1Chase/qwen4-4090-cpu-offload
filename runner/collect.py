"""Optional collection on one existing Linux/CUDA machine. No service or account management."""
import argparse
from pathlib import Path
import engine
from report import analyze


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path, help="Parent directory of UD-Q4_K_M")
    p.add_argument("--out", required=True, type=Path, help="New run directory")
    p.add_argument("--minutes", type=int, default=40, choices=range(1, 46), metavar="1..45")
    args = p.parse_args()
    if not args.server.is_file() or not args.weights.is_dir():
        p.error("Supply a local llama-server and weight directory")
    if args.out.exists():
        p.error("Output directory already exists")
    args.mode, args.threads, args.diagnostic, args.expect_vram = "gpu", 8, False, 24
    # This public adapter supplies elapsed work time only. It has no billing access.
    args.money = {"elapsed_s": 0, "work_s": 60 * args.minutes}
    run = engine.Run(args)
    run.run()
    count = analyze(run.out)
    print(f"{count} requests. Actual expert layer counts: {run.levels}.")
    if run.levels != [0, 4, 8]:
        print("Different feasible split. Use this run's report rather than comparing labels A/B/C.")
    print("The server has exited. Cloud users must release rented hardware separately.")


if __name__ == "__main__":
    main()
