# GPSNet project page

The `gh-pages` branch contains the static GPSNet site and its result downloads.
The palette and classification illustration draw on Wassily Kandinsky's
*Several Circles* (1926). [Public-domain Wikimedia Commons reproduction](https://commons.wikimedia.org/wiki/File:Vassily_Kandinsky,_1926_-_Several_Circles,_Gugg_0910_25.jpg)

## Preview

From a checkout of the `gh-pages` branch, run:

```bash
python3 -m http.server 8000
```

Open <http://localhost:8000> or open `index.html` directly. Select USP24 or
UMPS in the opening figure to compare each prediction with its Bento reference.
The selector, citation text, result tables, and navigation work without JavaScript.
An optional illustrated example in Overview shows nuclear localization.

## Result assets

- `img/u2os-13-12-{usp24,umps}.png` shows the same 13,155 retained RNAs in
  U-2 OS test cell 13-12. The figures use cases 1 (USP24) and 0 (UMPS) from
  the zero-indexed `outputs/rebuttal/interpretation/U2OS/seed42/` analysis.
  Point coordinates and segmentation contours from `attention_maps.npz` use the
  original aspect ratio restored with the cell's coordinate scales. Labels and
  thresholded predictions come from `cases.json`. The inputs and annotation
  sources are documented in [GPSBench](https://huggingface.co/datasets/king159/GPSBench).
- `data/results.json` records the values and provenance for the publication tables.
- `data/benchmark-results.csv` has computational-reference results across three seeds.
- `data/human-results.csv` has the human-consensus comparisons.
- `data/heldout-results.csv` has the strict Lung gene-holdout results.
- `data/runtime-results.csv` has the matched largest-cell timing measurements.
- `js/site.js` controls the result charts and mobile navigation.
- `js/classification.js` animates the synthetic RNA localization example.

## GitHub Pages

Set the publishing source to **GitHub Actions**. The workflow publishes the static
files from `gh-pages` when the repository becomes public and on subsequent pushes
to that branch. The **Deploy GPSNet project page** workflow also supports manual runs.
[Project website](https://personal-page.wjh.app/GPSNet/)
