"""Optuna search, one shared algorithm, independent verification and reporting."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--source', type=Path, default=ROOT / 'outputs/model_karsilastirma_v4')
    run.add_argument('--config', type=Path, default=ROOT / 'python_kodlari/ayarlar/optuna_v4.json')
    run.add_argument('--output', type=Path)
    for name in ['verify', 'report']:
        command = commands.add_parser(name); command.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'run':
        from optuna_automl.runner import run
        run(args.source, args.config, args.output)
    elif args.command == 'verify':
        from optuna_automl.verify import verify
        print(verify(args.run))
    else:
        from optuna_automl.report import report_run
        report_run(args.run)


if __name__ == '__main__': main()
