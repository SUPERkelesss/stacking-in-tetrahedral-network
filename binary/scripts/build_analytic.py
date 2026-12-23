#!/usr/bin/env python3
"""Build the linked research drafts in isolation (Python 3.11+, pdfLaTeX)."""
import argparse
from pathlib import Path
import re
import shutil
from subprocess import run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    'analytic':'paper/analytic/main.tex',
    'certificates':'paper/analytic/supplement.tex',
    'probes03':'paper/analytic/probes03.tex',
    'surface03':'paper/analytic/surface03.tex',
}


def build(target, out):
    src = ROOT/TARGETS[target]
    job = 'stacking-'+target
    with TemporaryDirectory(prefix=job+'-') as temporary:
        w = Path(temporary)
        cmd = ['pdflatex', '-no-shell-escape', '-halt-on-error', '-file-line-error',
               '-interaction=nonstopmode', '-output-directory='+str(w),
               '-jobname='+job, src.name]
        for _ in range(3):
            proc = run(cmd, cwd=src.parent, capture_output=True)
            if proc.returncode:
                raise SystemExit((proc.stdout+proc.stderr).decode('utf8','replace')[-3000:])
        log = (w/(job+'.log')).read_text(errors='replace')
        alerts = [s for s in log.splitlines() if re.search(
            r'Overfull|Missing character|undefined (references|citations)|'
            r'LaTeX Warning|multiply defined|rerunfilecheck Warning|duplicate ignored',s)]
        if alerts:
            raise SystemExit('\n'.join(alerts))
        out.mkdir(parents=True, exist_ok=True)
        pdf = job+'.pdf'
        shutil.copyfile(w/pdf, out/pdf)
        print('built', out/pdf)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'output/pdf')
    ap.add_argument('target',nargs='*',help=', '.join(TARGETS)+' (default all)')
    args = ap.parse_args()
    for key in args.target or TARGETS:
        if key not in TARGETS:
            ap.error(f'unknown document {key!r}')
        build(key,args.out.resolve())


if __name__ == '__main__':
    main()
