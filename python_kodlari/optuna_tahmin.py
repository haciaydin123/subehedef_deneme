"""Predict using a trusted native Optuna model bundle, without a new search."""
import argparse
from pathlib import Path
import pandas as pd
from optuna_automl.models import predict_saved

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    predict_saved(args.model, pd.read_csv(args.input, dtype={'sube_id': str})).to_csv(args.output, index=False, encoding='utf-8-sig')
