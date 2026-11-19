# GPSNet project page

The `gh-pages` branch contains the static GPSNet site and its result downloads.
The palette and classification illustration draw on Wassily Kandinsky's
*Several Circles* (1926). [Public-domain Wikimedia Commons reproduction](https://commons.wikimedia.org/wiki/File:Vassily_Kandinsky,_1926_-_Several_Circles,_Gugg_0910_25.jpg)

## Preview

From a checkout of the `gh-pages` branch, run:

```bash
python3 -m http.server 8000
```

Open <http://localhost:8000>. The page is also readable by opening `index.html`
directly. The classification demo plays once when the figure enters the
viewport, then offers replay. Reduced-motion mode shows the finished example.
The explanation, result tables, and navigation are available without JavaScript.

## Result assets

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
