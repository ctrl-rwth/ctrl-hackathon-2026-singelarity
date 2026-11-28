# Singelarity · 5-Primitive Policy Benchmark Scoreboard

_Last updated: 2026-11-28 20:23 · Sorted by Overall Pass % → Aligned % → Mean `max_edge` → Aborts_

| Rank | Policy | Stack | Suite | Physics | P1 Push Down | P2 Pull | P3 Turn | P4 Turn+Push | P5 Compound | **Overall Pass** | Aligned | Seated | Mean `max_edge` | Sweeps | Aborts |
| ---: | --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 🥇 | `v3_single_tight_pull_iter125` | `heuristic+prim` | 5-prim (N=1) | `mix` (back/20N) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | **0/5 (0%)** | 20% | 0% | +13.88 cm | 9.8 | 13 |
| 🥈 | `v4_g1_safe_tight_iter125` | `heuristic+prim` | 5-prim (N=1) | `mix` (back/20N) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | 0/1 (0%) | **0/5 (0%)** | 20% | 0% | +13.88 cm | 9.8 | 13 |

### Refresh Command
```bash
.venv/bin/python -m benchmarks.scoreboard --inputs runs/bench_5prim/*.json --out-md benchmarks/SCOREBOARD.md --out-html benchmarks/dashboard.html
```
