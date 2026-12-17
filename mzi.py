"""Run the single-path experiment directly from a source checkout."""

import sys
from importlib import import_module
from pathlib import Path

COMMANDS = {
    "demo": ("inference", "Denoise a reproducible, synthetic ring sequence"),
    "infer": ("inference", "Denoise a single video window without any target"),
    "verify": ("verify", "Check the released tensors, manifests, schedules and metrics"),
    "prepare": ("data.prepare", "Copy videos, prepare both targets and build the manifests"),
    "manifest": ("data.particle_solution_manifest", "Rebuild manifests from raw/ and derived/"),
    "train": ("training.cli", "Train the particle-solution curriculum"),
    "evaluate": ("evaluation.evaluate", "Score val, test or the separate test1 recordings"),
    "smoke": ("smoke", "Exercise the four training stages on tiny synthetic inputs"),
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python mzi.py COMMAND [OPTIONS]\n")
        for key, (_, description) in COMMANDS.items():
            print(f"  {key:10} {description}")
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command {command!r}. Run python mzi.py --help.")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    module = import_module(f"mzdenoise.{COMMANDS[command][0]}")
    if command in {"demo", "infer"}:
        module.main(demo=command == "demo")
    else:
        module.main()


if __name__ == "__main__":
    main()
