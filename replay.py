"""Regenerate Table S7 ("Linear Model Training Dataset") of Fan et al. 2025 with NumPy.

Recipe (one program, seeded once, draws in order):
  np.random.seed(123)
  FCS   = np.random.uniform(1.5, 7, 300)              # stream positions 0-299
  noise = np.random.uniform(-0.2, 0.2, (300, 3))      # stream positions 300-1199, row by row
  L*, a*, b* = linear interpolation of the 10 colour-card points (FCS 1-10) listed in the
               paper's supplementary script 'fruit color evaluation.py', at the unrounded FCS,
               plus the noise column for L*, a*, b*
Every value is then printed to 3 decimals.

Reads table_s7.csv (the published sheet), writes compare.csv, and exits non-zero unless every
cell equals the generated value rounded to 3 decimals.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# The 10 colour-card points (L, a, b, grade) from 'fruit color evaluation.py', lines 49-58
CARD = np.array([
    [81.72, -0.21, 38.62, 1],
    [80.84, -1.30, 62.14, 2],
    [86.06, -2.12, 72.72, 3],
    [84.40, 2.85, 89.86, 4],
    [80.65, 5.24, 80.84, 5],
    [79.83, 7.18, 76.68, 6],
    [78.15, 10.45, 72.89, 7],
    [76.51, 13.99, 71.50, 8],
    [74.62, 17.44, 69.89, 9],
    [70.49, 23.79, 64.70, 10],
])

np.random.seed(123)
fcs = np.random.uniform(1.5, 7, 300)
noise = np.random.uniform(-0.2, 0.2, (300, 3))
gen = {'FCS': fcs}
for j, col in enumerate(['L*', 'a*', 'b*']):
    gen[col] = np.interp(fcs, CARD[:, 3], CARD[:, j]) + noise[:, j]

rows = list(csv.DictReader(open(HERE / 'table_s7.csv', encoding='utf-8')))
assert len(rows) == 300
cols = ['FCS', 'L*', 'a*', 'b*']
out, ok, worst = [], {c: 0 for c in cols}, 0.0
for i, r in enumerate(rows):
    rec = {'sheet_row': r['sheet_row']}
    for c in cols:
        pub = float(r[c])
        g = float(gen[c][i])
        d = pub - g
        rec[f'{c}_published'] = r[c]
        rec[f'{c}_generated'] = repr(g)
        rec[f'{c}_diff'] = '0' if d == 0 else f'{d:.2e}'
        if round(g, 3) == pub:
            ok[c] += 1
        worst = max(worst, abs(d))
    out.append(rec)

with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for c in cols:
    print(f'{c:4s}: {ok[c]} of 300 cells equal the generated value rounded to 3 decimals')
print(f'largest |published - generated| = {worst:.7f} (half the printed step is 0.0005)')
total = sum(ok.values())
print(f'\n{total} of 1200 Table S7 cells reproduced by NumPy RandomState(123).')
sys.exit(0 if total == 1200 else 1)
