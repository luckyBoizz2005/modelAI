"""Generate or resume the 5,000-sample STEP5 FEM dataset and validate it."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset' / 'dataset_eit_STEP5_5000'
RUN = ROOT / 'stage2' / 'runs' / 'eit_STEP5_5000_generation'


def write_status(**info):
    tmp = RUN / 'status.tmp.json'
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, RUN / 'status.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--startup', type=Path, required=True, help='EIDORS startup.m')
    args = parser.parse_args()
    if not args.startup.is_file():
        raise FileNotFoundError(args.startup)
    matlab = shutil.which('matlab')
    if not matlab:
        raise FileNotFoundError('MATLAB executable not found on PATH')
    RUN.mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    try:
        if not (DATA / 'manifest.csv').is_file():
            write_status(state='running', phase='generation', runner_pid=os.getpid(), data=str(DATA))
            startup = args.startup.resolve().as_posix().replace("'", "''")
            batch = f"addpath('dataset'); generate_step5_5000('{startup}',false);"
            with (RUN / 'generation.log').open('ab') as log:
                subprocess.run([matlab, *(['-wait'] if os.name == 'nt' else []), '-batch', batch],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                               creationflags=flags)
        write_status(state='running', phase='validation', runner_pid=os.getpid(), data=str(DATA))
        with (RUN / 'validation.log').open('wb') as log:
            subprocess.run([sys.executable, '-B', 'dataset/inspect_eit_dataset.py', str(DATA)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=flags)
        summary = json.loads((RUN / 'validation.log').read_text(encoding='utf-8'))
        if summary['samples'] != 5000 or summary['splits'] != {'train': 4000, 'val': 500, 'test': 500}:
            raise ValueError('Unexpected dataset size or split counts')
        (RUN / 'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        write_status(state='complete', phase='data_ready', data=str(DATA), samples=summary['samples'])
    except Exception as error:
        write_status(state='failed', error=str(error), data=str(DATA))
        raise


if __name__ == '__main__':
    main()
