# Land-plot boundary correction

My solution to the BhuMe boundary take-home. The official plot boundaries of a village
are offset from where the fields really are. This moves them back and says how much to
trust each move.

## How it works

1. Takes the median offset between a few example truth plots and the official ones.
2. Flags plots whose drawn area differs from the recorded area by more than 40%.
3. Shifts the other plots by the median offset.
4. Scores confidence from area match, boundary signal and plot size.

`--per-plot` is experimental: it matches each plot against `boundaries.tif` using phase
cross-correlation, and falls back to the median shift when that is not trusted.
It has not been validated on real village data. On a synthetic test grid it matched
some plots to a neighbouring field, so it is off by default.

The `bhume/` helpers and `quickstart.py` come from the take-home starter kit.
`solve.py` is the solution.

## Run

Put the village files in `data/<village>/`: `input.geojson`, `imagery.tif`,
`example_truths.geojson` and optionally `boundaries.tif`.

    uv run solve.py data/<village>
    uv run solve.py data/<village> --per-plot

Output is written to `data/<village>/predictions.geojson`.
