#!/usr/bin/env python3
"""Make independent, single-file TeX copies of selected stacking manuscripts."""
from pathlib import Path
import argparse
import re

from build_analytic import ROOT, TARGETS

PAPER = ROOT / 'paper'
INPUT = re.compile(r'(?m)^\\input\{([a-zA-Z0-9_./-]+)\}%?[ \t]*$')


def flatten(path: Path, chain=()) -> str:
    path = path.resolve()
    name = path.relative_to(PAPER).as_posix()
    if path in chain:
        raise ValueError('Circular TeX input in ' + name)
    src = path.read_text(encoding='utf-8')

    def insert(m):
        sub = path.parent / (m[1]+'.tex')
        return flatten(sub, chain+(path,)).rstrip('\n')
    src = INPUT.sub(insert, src)
    if re.search(r'\\(input|include|includegraphics|bibliography)\b', src):
        raise ValueError('Unresolved dependency in '+name)
    return '% Source: paper/'+name+'\n'+src.rstrip('\n')+'\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target', nargs='*', help=', '.join(TARGETS)+' (default all)')
    ap.add_argument('--out', type=Path, default=ROOT/'output/tex',
                    help='Folder for stacking-<target>.tex')
    args = ap.parse_args()
    for key in args.target or TARGETS:
        if key not in TARGETS:
            ap.error('unknown document '+key)
        txt = flatten(ROOT / TARGETS[key])
        dest = args.out / ('stacking-'+key+'.tex')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(txt,encoding='utf-8',newline='\n')
        print(dest.name, len(txt.splitlines()), 'lines')


if __name__ == '__main__':
    main()
