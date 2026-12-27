# Project site and engineering blog

The `site/` directory serves a static site with no framework or build-time dependencies. GitHub Pages uploads the checked-in tree.

## Files

- `index.html` contains the landing page.
- `assets/` contains shared CSS, the site mark, and compressed generation previews in `gallery/`. The landing page and both README files reference these curated images; original PNGs remain generation evidence rather than web assets.
- `blog/posts/` contains the Markdown sources. `tools/build_blog.py` generates the blog index and individual HTML pages.

The repository root `assets/` directory contains the README banner.

## Publish a post

Add a Markdown file under `site/blog/posts/`. Set `title`, `date`, and `summary` in its frontmatter. Optional fields include `image` relative to `site/`, `caption`, `tags`, and `lang` for posts written in a language other than English. Generate the HTML and preview the site locally.

```bash
uv run python tools/build_blog.py
python3 -m http.server 8000 -d site
```

Commit the Markdown and generated HTML together. The generator also supports `--watch`.

## Deploy

Select **GitHub Actions** as the source in the repository's Pages settings, then dispatch the Pages workflow. Set `ONYX_DEPLOY_PAGES` to `true` to enable automatic deploys after changes to site files on `main`.

The homepage and both READMEs render their current-release performance tables from `benchmarks/results/current-release.json`. See the [release benchmark workflow](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release).

The November 18 [experiment post](blog/posts/four-rounds-one-byte-identical-teapot.md) shows the static chart and links to the original 34-frame animation. Regenerate both assets with `uv run python tools/build_progress_chart.py` from the repository root.

The reference edit chart uses three paired experiments on the same 1,280-token input. Run `python3 tools/build_edit_chart.py` to regenerate both SVGs from the accepted samples. CI runs the script with `--check`. Each solid segment compares a baseline and candidate within one experiment. Keep these comparisons separate from the release table.
