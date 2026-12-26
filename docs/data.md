# Data requirements and provenance

[Main guide](../README.md) · [中文指南](guide-zh.md)

## 1. Existing public excerpts

Each file in [data](../data/) has 3,000 rows. For an authorized local copy, `python tools/check_data.py --orders PATH_TO_ORDERS` compares each excerpt with the first 3,000 source rows. The command reads CSV files or ZIP members in memory. It normalizes header aliases and compares coordinates to ten decimal places. It prints counts without printing records. Without `--orders` it validates only the checked-in excerpts.

| City | Public excerpt | Local source name | Source fields used |
|---|---|---|---|
| Beijing | `SAMPLE_BEIJING.CSV` | `Mobike_bj2.csv` or `Mobike_bj2.zip` | order, user, bike, type, start/end times and coordinates |
| Shanghai | `SAMPLE_SHANGHAI.CSV` | `lak3.csv` | order, user, bike, count, start/end times and coordinates |
| Chengdu | `SAMPLE_CHENGDU.CSV` | `mobai_cd3.zip` | bike, start/end times and coordinates |
| Xi'an | `SAMPLE_XI'AN.CSV` | `mobai_xa3.zip` | bike, start/end times and coordinates |
| Xiamen | `SAMPLE_XIAMEN.CSV` | `dc_xm3.csv` | bike, start/end times and coordinates |

The existing excerpts correspond to source records. Treat timestamps, IDs and coordinates as potentially sensitive. Use the invented [six-trip fixture](../examples/synthetic_trips.csv) for teaching and tests. Never assume an existing public sample grants permission to redistribute a larger file.

## 2. Prepared choice inputs

Use files supplied by an authorized custodian. Paths can be passed directly to [run_choice.py](../code/simulation/run_choice.py). A full trip table has one row per trip sorted by `StartTime`. Each city has its own tables.

| Input | Expected fields and interpretation |
|---|---|
| `<city>-statistic.csv` | `BikeID` (integer), `StartTime`, `EndTime`, `StartLng`, `StartLat`, `EndLng`, `EndLat`, `d(km)`, `duration`. The two measurement columns are passed through without conversion. |
| `<city>-rank-all.csv` | One observed rank per row for a given experiment column such as `rank_300`. Nulls are ignored. This table is used only by `empirical`. |

The archived experiments include Jinhua, Lishui and Ningbo. Distinct datasets can have different rank columns. The trip and rank tables are read independently, not joined by row. The runner writes the nine fields above and one simulated bike column per repeat. Outputs retain detailed trajectories and require the same access controls as inputs.

## 3. Rebalancing experiments

The [city exports](../code/rebalancing/) read gridded orders, a city boundary and a separate frequency table. The table lists the basenames selected by each city's active configuration. The source code uses working-directory-relative paths. Check the working directory and every path before running a notebook export.

| City | Orders | Boundary | Raw rank distribution | Simulated assignment output |
|---|---|---|---|---|
| Beijing | `bj_1000m_2.csv` | `beijing.geojson` | `BEIJING_raw_rank.csv` | `bj_sim.csv` |
| Shanghai | `sh-1000m.csv` | `shanghai.geojson` | `SHANGHAI_raw_rank.csv` | `sh_sim.csv` |
| Jinhua | `jinhua-1000.csv` | `jinhua2.geojson` | `JINHUA_raw_rank.csv` | `jh_sim.csv` |
| Lishui | `lishui-v2.csv` | `lishui_liandu.geojson` | `LISHUI_raw_rank.csv` | `ls_sim.csv` |
| Ningbo | `ningbo-1000m.csv` | `ningbo_2.geojson` | `NINGBO_raw_rank.csv` | `nb_sim.csv` |

- The rank distribution has columns `x` and `y` for curve fitting. Confirm spatial scale, observation period, normalization and filtering before deriving it from a rank table. An aggregate usage distribution has different semantics even when its column names match.
- The grid reader is positional. Verify the city-specific timestamp format, column order, origin and destination cell IDs, grid resolution and boundary version. The Lishui export additionally reads `bj_1000m_2.csv` in an exploratory cell.
- Flow outputs use `Start, Start_x, Start_y, End, End_x, End_y, count, t`. Simulated assignment files contain an observed bike, a simulated bike and two timestamps. A flow table or simulated assignment cannot substitute for the input orders.
- [data_processing.py](../code/data_processing.py) is a historical Beijing notebook export. It reads intermediate files, writes local CSVs, shifts part of the timeline, and includes map configuration. Review intermediate steps and credentials before using it.
- Neither the example nor the existing public sample files supply all these inputs. The full historical workflows require additional authorized data and manual verification of notebook state.
