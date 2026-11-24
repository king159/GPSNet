# GPSNet project page

The `gh-pages` branch contains the static GPSNet site and its result downloads.
The opening artwork and palette draw on Wassily Kandinsky's
*Several Circles* (1926). [Public-domain Wikimedia Commons reproduction](https://commons.wikimedia.org/wiki/File:Vassily_Kandinsky,_1926_-_Several_Circles,_Gugg_0910_25.jpg)

## Preview

From a checkout of the `gh-pages` branch, run:

```bash
python3 -m http.server 8000
```

Open <http://localhost:8000> or open `index.html` directly. The result tables
and navigation work without JavaScript.

## Result assets

- `img/teaser.png` is the original paper teaser used in the Task section.
- `data/results.json` records values and provenance in separate `core` and `ablation` groups.
- `data/benchmark-results.csv` contains the main computational-reference comparison.
- `data/ablation-results.csv` contains GPSNet and the ablation and control results.
- `data/human-results.csv` has the human-consensus comparisons.
- `data/heldout-results.csv` has the strict Lung gene-holdout results.
- `data/runtime-results.csv` has the matched largest-cell timing measurements.
- `js/site.js` controls the result charts and mobile navigation.

## GitHub Pages

Set the publishing source to **GitHub Actions**. The workflow publishes the static
files from `gh-pages` when the repository becomes public and on subsequent pushes
to that branch. The **Deploy GPSNet project page** workflow also supports manual runs.
[Project website](https://personal-page.wjh.app/GPSNet/)
