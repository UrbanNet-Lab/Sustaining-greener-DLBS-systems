# Sustaining greener dockless bike-sharing systems

This repository contains experiments on **bike choice, spatial visitation and fleet rebalancing**. The runnable example below uses six synthetic trips. It exercises the choice model and its file interface without requiring private orders, external APIs or map services.

[中文使用指南](docs/guide-zh.md) · [Data and city inputs](docs/data.md) · [Historical simulation scripts](code/simulation/) · [Rebalancing experiments](code/rebalancing/)

## Run a small example

Use a fresh Python 3.11 environment. Run from the root of this repository. The output path must be new.

```sh
python -m pip install -r requirements.txt
python code/simulation/run_choice.py --mode empirical --trips examples/synthetic_trips.csv --ranks examples/synthetic_ranks.csv --output outputs/demo/simulation5.csv
python -m unittest discover -s tests -v
```

The CSV has six rows, nine trip fields and ten simulated bike ID columns, `bikeid_com_t1` through `bikeid_com_t10`. A blank simulated ID means the local search found no bike. To repeat the command, choose another output name. For restricted data, write results to a private location outside this checkout.

## Choose a model

The new [command-line runner](code/simulation/run_choice.py) combines the four historical strategies with the empirical choice experiment adapted from `simulation444.py`. Use `--seed` to set the random seed (default 42), `--repeats` for independent fleet resets (default 10) and `--radius` for the search square's half-width in geographic degrees. Defaults reproduce the **script settings**, which vary across experiments. Set the same window explicitly when comparing spatial policies.

| `--mode` | Selection from the available fleet | Historical output | Default half-width |
|---|---|---|---|
| `random` | Uniform across all bikes, no spatial filter | `simulation1.csv` | None |
| `spatial` | Uniform within the search square | `simulation2.csv` | 0.001° |
| `newest` | Uniform among at most ten bikes with the fewest uses | `simulation3.csv` | 0.001° |
| `top10` | Uniform among up to ten lowest scores (uses × idle minutes) | `simulation4.csv` | 0.003° |
| `empirical` | Draw a score rank using the observed frequency table | `simulation5.csv` | 0.0025° |

The historical filename `simulation_zipf.py` corresponds to `top10`. Its active code samples uniformly among up to ten candidates. `empirical` requires `--ranks` and accepts `--rank-column` (default `rank_300`). The column and geometric search window are separate settings.

### What the runner preserves

- The initial fleet uses the first recorded origin of each bike in the supplied trips. Each bike starts with one use. Each selected bike moves immediately to the destination. There is no extra in-transit exclusion. Overlapping trips can therefore produce negative idle times.
- Trips must be in start-time order. The legacy idle score uses whole minutes and a 30-day month convention. The default initial timestamp is `2020-09-13 23:30:00`. Use `--initial-time` for other periods within a single calendar year. Search bounds are rounded to four decimals.
- The empirical sampler uses positive ranks, orders the **observed** labels, and takes the prefix of their frequencies that fits the available fleet. Gaps are compressed as in the archived code. No fitted Zipf exponents are introduced.
- The runner uses a local seeded generator, deterministic ID ordering and an integer cumulative draw. Historical scripts did not record a common seed. Expect differences in individual draws. A row limit changes the initial fleet and is only useful for checking the pipeline.

## Inspect results and data availability

```sh
python tools/check_data.py
python code/scaling.py --input outputs/demo/simulation5.csv --average-runs --output outputs/demo/visit_share.csv
```

The first command checks the five tracked sample files. The last command consumes **ten** combined-score runs and computes destination visitation shares by rank using the historical spatial reference. Each rank is conditional on bikes reaching that rank, so the shares need not sum to one. With `--average-runs`, missing ranks in a run count as zero. Without that flag the original calculation keeps the first observation per rank and divides by ten. Use the flag for a ten-run mean.

## Scope and access

The public order excerpts, prepared choice inputs and city rebalancing inputs are three different datasets. The excerpts alone cannot reproduce the full experiments. [Data requirements](docs/data.md) lists the input names, cities, column sets and unresolved dependencies. For access to restricted records, contact the project maintainers and follow the applicable data agreements. Do not include private data or access links in issues or pull requests.

For historical scripts, see [additional imports](requirements-legacy.txt). The rebalancing programs are notebook exports with fixed paths, exploratory cells, local grid definitions and plotting steps. Review them before running. The auxiliary route script contacts an external service. It is unnecessary for the example. No full-city rebalancing or paper-level replication is claimed here.
