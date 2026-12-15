# Reproducing data in "Integrating whole-genome resequencing and machine learning to refine QTL analysis for fruit quality traits in peach" with a random number generator

**Summary**

- All **1,200 cells** of supplementary Table S7 ("Linear Model Training Dataset": 300 rows of
  FCS, L\*, a\*, b\*) are reproduced exactly, at the printed 3 decimals, by one NumPy program
  seeded with `np.random.seed(123)`.
- FCS is `np.random.uniform(1.5, 7, 300)`. L\*, a\* and b\* are straight-line interpolations,
  at each row's FCS, between the 10 colour-card points listed in the paper's own supplementary
  script `fruit color evaluation.py`, plus `np.random.uniform(-0.2, 0.2)` noise drawn next from
  the same stream.
- The Methods present Table S7 as the training set from ">300 yellow peaches" that "were
  sampled" and whose colour values "were recorded, corresponding to these 10 predefined grades".
  No sentence in the article says the table was generated.
- The cross-validation results printed in the paper (R² 0.969, MAE 0.211, RMSE 0.267) are
  exactly what the supplementary script's 5-fold procedure gives on these 300 generated rows.

**Paper.** Fan J., Wu J., Arús P., Li Y., Cao K., Wang L. "Integrating whole-genome
resequencing and machine learning to refine QTL analysis for fruit quality traits in peach."
*Horticulture Research* 2025; 12(7): uhaf087.
[doi:10.1093/hr/uhaf087](https://doi.org/10.1093/hr/uhaf087) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12365598).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** The article's supplementary archive `Web_Material_uhaf087.zip`
   (on the article page at [doi:10.1093/hr/uhaf087](https://doi.org/10.1093/hr/uhaf087), or in the
   PMC Open Access copy:
   <https://pmc-oa-opendata.s3.amazonaws.com/PMC12365598.1/Web_Material_uhaf087.zip>) contains
   `Table S7.xlsx`. Its single sheet `Table S7` has the headers `FCS`, ` L*`, ` a*`, ` b*` in row 2
   and the values in cells A3:D302. `table_s7.csv` in this repository is a transcription of those
   cells (with the sheet row number). The same archive holds the script
   `fruit color evaluation.py`, whose lines 49-58 list the 10 colour-card points used below.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Horticulture-Research-2025-PMC12365598-10.1093--hr--uhaf087-peach-colour-training-set.git
   cd Horticulture-Research-2025-PMC12365598-10.1093--hr--uhaf087-peach-colour-training-set
   ```
3. **Install.** Python 3, then:
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's legacy `RandomState` (`np.random.seed`), whose stream has not changed
   between NumPy versions.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   FCS : 300 of 300 cells equal the generated value rounded to 3 decimals
   L*  : 300 of 300 cells equal the generated value rounded to 3 decimals
   a*  : 300 of 300 cells equal the generated value rounded to 3 decimals
   b*  : 300 of 300 cells equal the generated value rounded to 3 decimals
   largest |published - generated| = 0.0004997 (half the printed step is 0.0005)

   1200 of 1200 Table S7 cells reproduced by NumPy RandomState(123).
   ```
   Success is the last line `1200 of 1200 ...` and exit status 0. The script also writes
   `compare.csv` with the published value, the generated value and their difference for every
   cell.
5. **Check it by hand, without this repository's code.** In any Python session with NumPy:
   ```python
   import numpy as np
   np.random.seed(123)
   fcs = np.random.uniform(1.5, 7, 300)
   noise = np.random.uniform(-0.2, 0.2, (300, 3))
   card_L = [81.72, 80.84, 86.06, 84.40, 80.65, 79.83, 78.15, 76.51, 74.62, 70.49]
   L = np.interp(fcs, range(1, 11), card_L) + noise[:, 0]
   print(np.round(fcs[:4], 3))
   print(np.round(L[:4], 3))
   ```
   prints
   ```
   [5.331 3.074 2.748 4.532]
   [80.185 85.771 84.688 82.294]
   ```
   These are Table S7 cells A3:A6 (FCS 5.331, 3.074, 2.748, 4.532) and B3:B6 (L\* 80.185,
   85.771, 84.688, 82.294).

## Table S7

Table S7 is titled "Table S7. Linear Model Training Dataset". The Methods (section "Development
of a color grading evaluation system for yellow peaches using machine learning models") describe
it:

> "This model was trained on color difference values derived from a standard color card
> representing 10 levels of yellow peach color. Specifically, >300 yellow peaches were sampled and
> their L, a\*, and b\* values were recorded, corresponding to these 10 predefined grades. The
> collected dataset was then split into 70% for training and 30% for testing."

and, later in the same section, "the training dataset is available in Table S7". The Results
(section "Fruit color evaluation and QTL mapping with machine learning models") report: "To
evaluate the robustness of FCS, a 5-fold cross-validation was conducted, resulting in an average
coefficient of determination (R2) of 0.969 (±0.01), mean absolute error (MAE) of 0.211 (±0.02),
and root mean squared error (RMSE) of 0.267 (±0.03)." The fitted model then turns the progeny's
colorimeter readings into the FCS trait used for QTL mapping (qFC4, qFC5).

The supplementary script `fruit color evaluation.py` describes the same survey in its comments
("over 300 mature yellow peaches were used to record the L, A and B values corresponding to the
color card grades in detail"). Its data block holds only the 10 colour-card rows, with the
comment "This is just an example; replace it with your actual data."

## Finding

The complete program that produces every cell of Table S7:

```python
import numpy as np

# The 10 colour-card points from the supplementary script 'fruit color evaluation.py',
# lines 49-58: grade 1 to grade 10, each with its L, a and b value.
GRADE  = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
CARD_L = [81.72, 80.84, 86.06, 84.40, 80.65, 79.83, 78.15, 76.51, 74.62, 70.49]
CARD_A = [-0.21, -1.30, -2.12, 2.85, 5.24, 7.18, 10.45, 13.99, 17.44, 23.79]
CARD_B = [38.62, 62.14, 72.72, 89.86, 80.84, 76.68, 72.89, 71.50, 69.89, 64.70]

np.random.seed(123)

# Column FCS (A3:A302): 300 uniform draws between 1.5 and 7 (stream positions 0-299)
fcs = np.random.uniform(1.5, 7, 300)

# Noise for L*, a*, b*: 300 rows of 3 uniform draws between -0.2 and 0.2,
# filled row by row (stream positions 300-1199)
noise = np.random.uniform(-0.2, 0.2, (300, 3))

# Columns L*, a*, b* (B3:D302): the card values interpolated in a straight line
# at each row's unrounded FCS, plus that row's noise
L = np.interp(fcs, GRADE, CARD_L) + noise[:, 0]
a = np.interp(fcs, GRADE, CARD_A) + noise[:, 1]
b = np.interp(fcs, GRADE, CARD_B) + noise[:, 2]

# Table S7 prints every value to 3 decimals
for row in range(300):
    print(round(fcs[row], 3), round(L[row], 3), round(a[row], 3), round(b[row], 3))
```

- **FCS, 300 of 300 cells.** A flat (uniform) spread from 1.5 to 7, continuous, never a whole
  number: 292 distinct values, from 1.515 to 6.978. The Methods describe 10 predefined grades.
- **L\*, a\*, b\*, 900 of 900 cells.** Each value is the line between the two neighbouring
  card points, evaluated at the row's FCS, plus noise uniform on [−0.2, 0.2]. The interpolation
  uses the **unrounded** FCS, not the 3-decimal value printed in column A.
- **Stream positions.** One seed and one stream: FCS takes draws 0-299, the noise draws
  300-1199, in row order (L\*, a\*, b\* of the first row, then of the second row, and so on). No draw is skipped.
- Card grades 8, 9 and 10 are never reached, because FCS stays below 7.
- The paper does not say that the values were simulated.

"How to reproduce" above shows how to run and check it.

## Published vs generated values

First five and last three rows; `compare.csv` has all 1,200 cells (generated values unrounded,
shown here at 3 decimals).

<table>
<tr><th rowspan="2">sheet row</th><th colspan="2">FCS</th><th colspan="2">L*</th><th colspan="2">a*</th><th colspan="2">b*</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>3</td><td>5.331</td><td>5.331</td><td>80.185</td><td>80.185</td><td>5.97</td><td>5.970</td><td>79.268</td><td>79.268</td></tr>
<tr><td>4</td><td>3.074</td><td>3.074</td><td>85.771</td><td>85.771</td><td>-1.863</td><td>-1.863</td><td>74.134</td><td>74.134</td></tr>
<tr><td>5</td><td>2.748</td><td>2.748</td><td>84.688</td><td>84.688</td><td>-1.897</td><td>-1.897</td><td>70.078</td><td>70.078</td></tr>
<tr><td>6</td><td>4.532</td><td>4.532</td><td>82.294</td><td>82.294</td><td>4.151</td><td>4.151</td><td>85.124</td><td>85.124</td></tr>
<tr><td>7</td><td>5.457</td><td>5.457</td><td>80.194</td><td>80.194</td><td>6.094</td><td>6.094</td><td>78.92</td><td>78.920</td></tr>
<tr><td colspan="9">sheet rows 8-299: see compare.csv</td></tr>
<tr><td>300</td><td>6.153</td><td>6.153</td><td>79.664</td><td>79.664</td><td>7.492</td><td>7.492</td><td>76.284</td><td>76.284</td></tr>
<tr><td>301</td><td>2.182</td><td>2.182</td><td>81.643</td><td>81.643</td><td>-1.362</td><td>-1.362</td><td>64.013</td><td>64.013</td></tr>
<tr><td>302</td><td>4.781</td><td>4.781</td><td>81.62</td><td>81.620</td><td>4.914</td><td>4.914</td><td>82.696</td><td>82.696</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **The paper's cross-validation figures are those of the 300 generated rows.** The supplementary
   script's procedure (scikit-learn `KFold(n_splits=5, shuffle=True, random_state=42)` with
   `LinearRegression`, reimplemented in NumPy in `checks.py`) applied to all 300 rows of Table S7
   gives R² 0.969 (sd 0.009), MAE 0.211 (sd 0.021), RMSE 0.267 (sd 0.036). The paper prints 0.969
   (±0.01), 0.211 (±0.02) and 0.267 (±0.03); the three means agree to the printed digits, and the
   RMSE spread is 0.036 against the printed ±0.03.
2. The same procedure on the script's own 10 card rows gives R² 0.734, MAE 0.855, RMSE 0.985, so
   the printed figures do not come from the script as shipped.
3. **FCS is continuous, not graded.** None of the 300 FCS values is a whole number; their counts
   in half-unit bins from 1.5 to 7.0 are 24, 29, 22, 32, 31, 25, 35, 28, 23, 26, 25.
4. **The colour values lie within ±0.2 of the card lines.** Using the published (rounded) FCS,
   L\*, a\*, b\* minus the interpolated card value run from −0.1990 to +0.2002, −0.2001 to
   +0.1986 and −0.2006 to +0.1978, with SDs 0.1195, 0.1166 and 0.1146, against 0.1155 for a
   uniform spread on [−0.2, 0.2].
5. **Table S2's FCS values are not the Table S7 model applied to Table S2's colour values.**
   Table S2 ("Phenotypic data of the individuals of the SF × ZP population") gives FCS and L\*,
   a\*, b\* for 135 progeny in 2021 and 84 in 2022. All of these FCS values are multiples of 0.25,
   from 1.5 to 7.5. The linear model fitted to Table S7 (b0 = −16.053, b1 = 0.2430, b2 = 0.5148,
   b3 = −0.0163) applied to the same rows' L\*, a\*, b\* gives −1.65 to 30.66 (2021) and 0.48 to
   29.57 (2022), with correlations r = 0.070 and 0.064 against the printed FCS.
   `table_s2_colour.csv` is the transcription of those Table S2 columns.

## Figure 4A

Figure 4A shows the 10 colour-card points (a 3-D L\*/a\*/b\* view and the "Fruit Color
Comprehensive Score" against "Label"), not the 300 rows of Table S7, so no figure comparison was
made for this finding.

## Not explained

- Nothing in Table S7 is left unreproduced: all 1,200 cells equal the generated values.
- How the card-point script, which the paper says lets users "input any [L, a\*, b\*] triplet",
  relates to the FCS values printed in Table S2 is not established here (observation 5). Those
  values are steps of 0.25, which a regression prediction would not give.
- The paper describes a 70%/30% split of ">300" peaches. Table S7 has exactly 300 rows, and no
  test-set rows are published.

## Open checks

- Whether the publisher's version of the supplementary material, or a later correction, contains
  a different Table S7.
- Whether a thesis or preprint by the first author has an earlier version of the colour model or
  its training data; none was searched for beyond the article and its supplement.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Web_Material_uhaf087.zip: Table S7.xlsx [Table S7] | `np.random.seed(123)`, then `1.5 + 5.5 * np.random.random_sample(300)` | `rng(123)`, then `1.5 + 5.5 * rand(300, 1)` | 0–299 | 300 of 300 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this file |
| `table_s7.csv` | Table S7, cells A3:D302, transcribed, with the sheet row |
| `table_s2_colour.csv` | Table S2's FCS, L\*, a\*, b\* columns (2021 and 2022), transcribed |
| `replay.py` | regenerates Table S7 with NumPy, compares every cell, writes `compare.csv` |
| `compare.csv` | published, generated and diff for each of the 1,200 cells |
| `checks.py` | cross-validation recomputed, FCS and noise patterns, Table S2 comparison |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Acknowledgements). "This work was financially supported by the National Key Research and Development Program (grant nos. 2023YFE0105400, 2022YFD1200503), the National Natural Science Foundation of China (32102328, 32472701), China Agriculture Research System (grant no. CARS-30-1-04), and the China Scholarship Council."
