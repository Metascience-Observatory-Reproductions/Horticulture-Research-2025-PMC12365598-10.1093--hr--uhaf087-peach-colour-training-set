"""Consistency checks on Table S7 of Fan et al. 2025 that use no random-number generator.

Reads table_s7.csv (Table S7, transcribed) and table_s2_colour.csv (the colour columns of
Table S2, transcribed). NumPy only; the cross-validation reimplements scikit-learn's
KFold(n_splits=5, shuffle=True, random_state=42) and LinearRegression, as used in the
paper's supplementary script 'fruit color evaluation.py'.
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

CARD = np.array([   # 'fruit color evaluation.py', lines 49-58: L, a, b, grade
    [81.72, -0.21, 38.62, 1], [80.84, -1.30, 62.14, 2], [86.06, -2.12, 72.72, 3],
    [84.40, 2.85, 89.86, 4], [80.65, 5.24, 80.84, 5], [79.83, 7.18, 76.68, 6],
    [78.15, 10.45, 72.89, 7], [76.51, 13.99, 71.50, 8], [74.62, 17.44, 69.89, 9],
    [70.49, 23.79, 64.70, 10]])

rows = list(csv.DictReader(open(HERE / 'table_s7.csv', encoding='utf-8')))
T = np.array([[float(r[c]) for c in ('FCS', 'L*', 'a*', 'b*')] for r in rows])
fcs, lab = T[:, 0], T[:, 1:]
n = len(T)


def fit(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def predict(beta, X):
    return beta[0] + X @ beta[1:]


def cv5(X, y, seed=42):
    """scikit-learn KFold(5, shuffle=True, random_state=seed) with LinearRegression."""
    idx = np.arange(len(y))
    np.random.RandomState(seed).shuffle(idx)
    sizes = np.full(5, len(y) // 5)
    sizes[:len(y) % 5] += 1
    r2, mae, rmse, start = [], [], [], 0
    for s in sizes:
        test = idx[start:start + s]
        train = np.setdiff1d(idx, test)
        start += s
        p = predict(fit(X[train], y[train]), X[test])
        e = y[test] - p
        r2.append(1 - (e ** 2).sum() / ((y[test] - y[test].mean()) ** 2).sum())
        mae.append(np.abs(e).mean())
        rmse.append(np.sqrt((e ** 2).mean()))
    return [(np.mean(v), np.std(v)) for v in (r2, mae, rmse)]


k = 0


def obs(text):
    global k
    k += 1
    print(f'{k}. {text}')


# 1. The paper's cross-validation figures
(r2m, r2s), (mm, ms), (rm, rs) = cv5(lab, fcs)
obs(f'5-fold cross-validation (KFold shuffle, random_state=42, as in the supplementary script) of '
    f'FCS ~ L* + a* + b* on all {n} rows of Table S7: R2 = {r2m:.3f} (sd {r2s:.3f}), '
    f'MAE = {mm:.3f} (sd {ms:.3f}), RMSE = {rm:.3f} (sd {rs:.3f}). '
    f'The paper reports R2 0.969 (±0.01), MAE 0.211 (±0.02), RMSE 0.267 (±0.03).')
(c2m, c2s), (cm, cs), (crm, crs) = cv5(CARD[:, :3], CARD[:, 3])
obs(f'The same cross-validation on the 10 colour-card rows that the supplementary script itself '
    f'loads gives R2 = {c2m:.3f}, MAE = {cm:.3f}, RMSE = {crm:.3f}; it does not give the paper\'s figures.')

# 3. FCS is continuous, not 10 grades
grades = np.round(fcs)
on_grade = int((np.abs(fcs - grades) < 1e-9).sum())
obs(f'FCS in Table S7: {len(np.unique(fcs))} distinct values among {n}, from {fcs.min():.3f} to '
    f'{fcs.max():.3f}; {on_grade} are whole numbers. The Methods describe "10 predefined grades".')
counts = np.histogram(fcs, bins=np.arange(1.5, 7.6, 0.5))[0]
obs(f'FCS counts in half-unit bins from 1.5 to 7.0: {counts[:-1].tolist()} '
    f'(a flat spread over 1.5-7; no value at or above 7, so card grades 8, 9 and 10 are not represented).')

# 5. L*, a*, b* sit within +-0.2 of straight lines between the card points
interp = np.column_stack([np.interp(fcs, CARD[:, 3], CARD[:, j]) for j in range(3)])
res = lab - interp
obs('L*, a*, b* minus the linear interpolation of the 10 card points at each row\'s published FCS: '
    + ', '.join(f'{c} from {res[:, j].min():+.4f} to {res[:, j].max():+.4f} (sd {res[:, j].std():.4f})'
                for j, c in enumerate(('L*', 'a*', 'b*')))
    + f'. A uniform spread on [-0.2, 0.2] has sd {0.4 / np.sqrt(12):.4f}.')

# 6. The fitted model applied to the progeny colour values of Table S2
s2 = list(csv.DictReader(open(HERE / 'table_s2_colour.csv', encoding='utf-8')))
beta = fit(lab, fcs)
for yr in ('2021', '2022'):
    pairs = []
    for r in s2:
        v = [r[f'FCS_{yr}'], r[f'L_{yr}'], r[f'a*_{yr}'], r[f'b*_{yr}']]
        try:
            v = [float(x) for x in v]
        except ValueError:
            continue
        pairs.append((v[0], predict(beta, np.array(v[1:]))))
    p = np.array(pairs)
    quarter = int((np.abs(p[:, 0] * 4 - np.round(p[:, 0] * 4)) < 1e-9).sum())
    obs(f'Table S2, {yr}: {len(p)} progeny with FCS, L*, a*, b* all given. Their FCS values run from '
        f'{p[:, 0].min()} to {p[:, 0].max()}, and {quarter} of {len(p)} are multiples of 0.25. The linear model '
        f'fitted to Table S7 (b0 = {beta[0]:.3f}, b1 = {beta[1]:.4f}, b2 = {beta[2]:.4f}, b3 = {beta[3]:.4f}) '
        f'applied to the same rows\' L*, a*, b* gives {p[:, 1].min():.2f} to {p[:, 1].max():.2f}; '
        f'correlation with the printed FCS r = {np.corrcoef(p.T)[0, 1]:.3f}.')
