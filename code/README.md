# SIMPL — code for "Mining Sparse Intent Prototypes from Desktop Activity for Proactive Agent Intervention"

**Tingyu Cao**\*, **Yuanbo Tang**\*, Yan Tang, Keer Hu, Huaze Tang, Yang Li†
(\* equal contribution, † corresponding author)

AAAI-27 (Main Technical Track) · [Repository](https://github.com/vizn-ava/SIMPL) ·
[Technical appendix (PDF)](../appendix/Appendix_AAAI27_46418.pdf) · Paper: AAAI-27 proceedings (link to follow)

> **Scope.** This release provides the full code framework used in the paper. It is not
> packaged for one-click reproduction: data paths are placeholders (`<PROJECT_ROOT>`,
> `SIMPL_DATA_ROOT`), the original LLM snapshot (`qwen3-max-2025-09-23`) is retired, and
> private volunteer data are not released.

What that means in practice:

- Every `.py` file compiles, and the core library (`config`, `src/`, `proagent/`) imports
  without data or API keys.
- Without any data you can regenerate Figure 3 from the released codebook, and Figure 4 and
  the appendix LOUO figure from their reported numbers:
  `python figure_scripts/gen_camera_small_figs.py`.
- With ProAgentBench (see [Data](#data)) and a DashScope API key, the benchmark-side
  pipeline (embedding, SIMPL training, card mining, memory baselines, single-call evaluation)
  can be re-run. LLM outputs will differ from the paper because the snapshot it used is gone.
- The raw-stream experiments (16 × 256 hierarchy, transfer, Figure 2(c), appendix F) need
  the private volunteer corpus and cannot be re-run from this repository.
- Some scripts still contain literal placeholders (`<PROJECT_ROOT>`, `<TEST_VOLUNTEER_ID>`,
  `<PROAGENTBENCH_ROOT>`) where the original code hard-coded a local path or an internal ID.
  Replace them with your own paths before running those scripts.

## Naming map (paper ↔ code)

The code predates the final naming in the paper. Identifiers, file names, CLI flags, and JSON
keys were deliberately left unchanged so that the scripts keep reading each other's outputs;
user-facing figure titles and printed headers say SIMPL.

| Paper | Code |
|---|---|
| SIMPL encoder (simplex codes, mirror-descent steps) | `GA-SAE`, class `GASAE` in `src/models/ga_sae.py`; scripts `ga_sae_*.py`; checkpoints `gasae*.pt` |
| SIMPL with the When-label term, λ_cal > 0 | `GA-SAE-C`, `train_gasae_c` in `scripts/ga_sae_v2_lab.py`; `lam_cal` / `lam` |
| SIMPL injection (prototype block in the prompt) | `ArchMemory` in `proagent/memory.py`; `--memory arch*`; run files `*_mem-arch*.jsonl` (mem-arch = SIMPL injection) |
| intent prototype / card | pattern card, `模式卡`, `pattern_cards.json` |
| help rate p_j | `p_help` |
| base prior Σ_j w_j p_j | `p_mix` |
| calibrated help score | stacked scorer in `scripts/arch_stacked_scorer.py` |
| *paperd* single-call protocol | `--protocol paperd` (`proagent/prompting.py`) |
| raw stream (28,528 events; 13,251 after de-overlapping with benchmark test windows) | `28k` (`emb28k_*.parquet`, `ga_sae_28k*.py`); the de-overlap step is called the "leak filter" in code |
| benchmark users U01–U14; LOUO users L1–L5; raw-stream volunteers V01–V17 | pseudonyms `P01`–`P15` in split definitions and LOUO rotations; internal directory IDs `志愿者N` |

Result-row labels written by the comparison scripts (e.g. `"GA-SAE (strict)"`) also keep the
internal name. Prompt templates, data labels, and many printed log messages are in Chinese,
because the benchmark contexts and the prompts used in the paper are Chinese.

## Layout

```
config.py            paths (SIMPL_DATA_ROOT / SIMPL_OUTPUT_ROOT), embedding model, early dictionary defaults
experiments.yaml     hyper-parameters of the early segment-level pipeline
requirements.txt     Python dependencies (lower bounds; the versions we ran are noted)
train_dict*.py, train_behdl_l1.py   early segment-level dictionary learning
src/                 core library
  models/ga_sae.py     SIMPL encoder
  models/gated_sae.py, models/zoo_sae.py, models/behdl.py   baseline encoders
  qwen_embed.py, segment.py, build_tensor.py, load_events.py
proagent/            ProAgentBench task layer
  data.py              sample pool, official splits, context rendering
  prompting.py         paperd prompt;  parsing.py  output parsing;  metrics.py  When / Intent / SemSim
  memory.py            SIMPL injection (ArchMemory) and the six memory baselines + KG
scripts/             experiment drivers (147 files; includes exploratory analyses beyond the paper)
figure_scripts/      figure and appendix-table generators
tools/               sanitize_atlas_html.py (privacy scrub for generated HTML pages)
data/                codebook_K64_cards.json (released K=64 codebook, aggregate fields only)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Developed on Python 3.12 with PyTorch 2.x. Dictionary learning at K=64 takes about a minute
on one consumer GPU and also runs on CPU; the cost of the full pipeline is dominated by remote
embedding and LLM calls. `scripts/pa_crosscheck_official.py` additionally imports
`proactive_env`, the official ProAgentBench evaluator, which ships with the benchmark.

Environment variables (a `.env` file next to `config.py` is read automatically; never commit it):

```bash
export DASHSCOPE_API_KEY=...         # text-embedding-v3, qwen3-max, qwen3-8b (DashScope, OpenAI-compatible)
export PROAGENTBENCH_ROOT=...        # folder with the two ProAgentBench sample-pool files
export PROAGENTBENCH_SPLIT_DIR=...   # optional; defaults to $PROAGENTBENCH_ROOT/splits
export SIMPL_DATA_ROOT=...           # your own raw activity corpus (raw-stream experiments only)
export SIMPL_OUTPUT_ROOT=...         # optional; defaults to ./outputs
```

The paper's runs used `qwen3-max-2025-09-23`, which is no longer served. The model name is
hard-coded in 20 scripts, mostly in the result file names they read; pass another model with
`--model` and update those file names if you re-run.

## Data

**ProAgentBench** (Tang et al., 2026, [arXiv:2602.04482](https://arxiv.org/abs/2602.04482)) is
the evaluation benchmark. Obtain it from its official release and follow its terms; it is not
redistributed here. `proagent/data.py` expects `llm_dataset_3000_final.json` and
`non_llm_dataset_3000_with_summaries.json` (together the 6,000-sample pool) in
`PROAGENTBENCH_ROOT`, and the official split files (`test.jsonl`, ...) in
`PROAGENTBENCH_SPLIT_DIR`. The temporal 70/30 split used in the paper (4,195 train / 1,805 test)
is computed inside the scripts from the pool timestamps. Split definitions and LOUO rotations
name users by pseudonyms (`P01`–`P15`); the mapping to benchmark user names is intentionally not
shipped, so substitute the user identifiers of your copy.

**The volunteer activity corpus is not released.** It is a privacy-processed desktop-activity
collection from 17 consenting volunteers, governed by the consent terms in the paper's Ethical
Statement. To run the raw-stream scripts on your own corpus, `src/load_events.py` expects one
directory per participant under `SIMPL_DATA_ROOT` (prefix `VOLUNTEER_PREFIX` in `config.py`),
each holding a SQLite file `DB_FILENAME` with an `events` table (`id`, `start_time`, `app_name`,
`is_llm_event`, `event_summary`), plus `SIMPL_DATA_ROOT/volunteer_id_map.csv` (index, benchmark
user name, participant directory). Some raw-stream scripts also read per-participant JSON exports
with screenshot-level summaries.

**Released codebook** — `data/codebook_K64_cards.json` is the K=64 codebook of the main paper
(λ_cal = 0 dictionary). It holds aggregate fields only: `proto_id`, the auto-generated Chinese
`name`, `name_en` (verbatim as printed in appendix Tables 9–10), `name_generalized`, `p_help`,
`lift`, `support`, `stratum`, and `intent_dist`. Support, p_j, lift, and the top intents match
appendix Tables 9–10 for all 64 cards. Ten names are generalized for privacy (the eight cards
marked † in Tables 9–10, plus #06 and #58); no number changed. Verbatim contexts and exemplar
queries (`exemplars`, `contexts_rich` in the internal card files) are withheld: they quote
volunteer activity word for word. The codebook backs Table 2 and Figure 3 of the paper and
Tables 8–10 and Figure 7 of the appendix.

## Paper results → scripts

Numbering follows the camera-ready paper and the public appendix. "Included" means the code
path exists; running it still needs the data listed above. All runs use the temporal 70/30
split unless noted.

| Result | Scripts | Status |
|---|---|---|
| Table 1 (configurations) | text only | — |
| Table 2 (example cards), appendix Tables 8–10 | `ga_sae_embed_official.py` → `ga_sae_run_official.py` (λ_cal = 0) → `ga_sae_mine_patterns.py` → `build_cards_generic.py`; tables via `figure_scripts/gen_appendix_assets.py`; numbers checkable against `data/codebook_K64_cards.json` | included |
| Table 3 (encoder comparison, strict-masked), incl. dense probe, kNN and app-only priors | `sae_zoo_v2.py`, `sae_zoo_v2_fill.py`, `sae_zoo_v2_extra.py`, `ga_sae_c_masked.py`, `masked_offline_eval.py`, `ga_sae_knn_prior.py` | included |
| Table 4 (main results) | one `pa_run_eval.py --model <llm> --n 0 --split time7030_test --memory {none,kg,membank,genagents,expel,hipporag,awm,arch}` run per row, after `build_mem_baselines.py`. SIMPL λ_cal = 0.3: `export_gasae_c.py`, then `build_cards_generic.py --out-dir outputs/proagent/arch_zoo/gasae_c`, then `--memory arch-custom --arch-dir` that directory. `_downstream_board.py` tabulates part of the rows | partial: no single script assembles the table |
| McNemar tests (e.g. vs ExpeL, p < 1e-6) | `pa_offline_stats.py`, `_pm_mcnemar.py`, `_hybrid_analysis.py` | partial: the ready-made pairs are ZS / KG / TopK / hybrid; other pairs need the same code pointed at the corresponding run files |
| User-clustered bootstrap over 14 users (+8.6 vs HippoRAG, +5.8 vs ExpeL) | — | not included |
| Prior swap: TopK-SAE prior 86.2, kNN hybrid 82.1 (appendix Table 20) | `--memory arch-custom` / `arch-hybrid`, `_hybrid_analysis.py`, `_harden_sanity.py`, `_balanced_eval.py` | included |
| Dense probe injected through the same channel (90.0 vs 87.8, `qwen3.7-max-2026-06-08`) | — | not included |
| Figure 1 | the camera-ready figure is a designed schematic; `gen_teaser_fig.py` and `gen_mechanism_fig.py` draw earlier versions | not generated by code |
| Figure 2 (atlas) | `figure_scripts/gen_atlas_fig.py` (needs the trained checkpoint, embedding cache, and `hierarchy.json`); the camera-ready PDF keeps its scatter and sunburst graphics and re-typesets the labels at print size | included; needs private data for panel (c) |
| Figure 3 (lift histogram), appendix Figure 7 | `figure_scripts/gen_camera_small_figs.py` (reads the released codebook); the camera-ready PDF redraws it from the same counts with larger type | included, runs without data |
| Figure 4 (main bars, cold start), appendix Figures 14–15 | `figure_scripts/gen_camera_small_figs.py` (reported numbers; the camera-ready PDF redraws it from the same numbers with larger type); cold-start and 1:1 balanced evaluation: `_cold_eval_arch.py`, `_balanced_eval.py`, `pa_offline_stats.py` | included |
| Naming checks: 4-way name matching 96.9%, NMI vs. app, graded naming audit | `card_name_judge.py`, `ga_sae_knn_prior.py`, `audit_names_6k.py`, `audit_names_llm.py`, `gen_human_audit.py`, `score_human_audit.py` | included |
| Appendix Tables 6–7, 14–16, 21, 23; Figures 5, 10, 11, 13 | `figure_scripts/gen_appendix_assets.py` | included |
| Appendix Figures 6, 8, 9 | `figure_scripts/gen_appendix_figs2.py` | included |
| Appendix Table 11 (raw-stream K-scan), Table 12 (transfer), Table 13 (themes), Figure 12 (browser) | `mine_28k_with_summary.py`, `ga_sae_28k.py`, `ga_sae_28k_scale.py`, `ga_sae_28k_hier.py`, `rename_28k_names.py`, `rename_themes_v2.py`, `translate_hier_names.py`, `transfer_matched_eval.py`, `gen_hier_browser.py` | included; needs the private raw stream (the screenshot tool for Figure 12 is not included) |
| Appendix Table 17 (offline comparison, unmasked), Table 18 (SAE sweeps), Table 19 (kNN k-sweep) | `ga_sae_run_official.py`, `ga_sae_method_ablation.py`, `sae_baseline_zoo.py`, `sum_template_zoo.py`, `ga_sae_knn_prior.py` | included |
| Appendix Table 22 (author-response ablations on `qwen3.7-max-2026-06-08`: no calibrator, equal weights, random cards, no p_j, history-only, label-free SAE cards, cards + ExpeL, 14-user offline LOUO) | — | not included |
| λ_cal = 0.3 K-scan on `qwen3.7-max-2026-06-08` | — | not included |
| Appendix Table 24 and Figure 16 (injection ablations, λ_cal = 0) | `pa_run_eval.py --memory {arch-plain,arch-no-intent,arch-prior-only,arch-how,arch-masked,arch}`; figure: `gen_paper_figures.py` (`fig_ablation`) | included |
| K ∈ {16, 32, 64, 128} (λ_cal = 0, qwen3-max) | `ga_sae_k_ablation.py`, `ablation_K16.py`, `--memory arch-k16/arch-k32/arch-k128` | included |
| Appendix Table 25 and Figure 17 (LOUO L1–L5) | `ga_sae_louo_train.py`, `ga_sae_run_louo.py`, `build_cards_generic.py --exclude-user`, `pa_run_eval.py --split user --memory arch-custom --arch-cal louo`, `_louo_summary.py`, `_harden_sanity.py`; figure: `gen_camera_small_figs.py` | partial: the five rotations are spread over two summary scripts and named by `P##` codes |
| Train-leakage / trivial-rule audit | `_leak_audit.py` | included |

Also not included: the λ_cal = 0.3 checkpoint, the 16 × 256 hierarchical codebook, the
populated pattern browser and human-audit interface, the graded audit reports, and per-sample
prediction records. Appendix N describes which of these may follow after an ethics review.

## Privacy notes for anyone running this code on private data

- **HTML generators embed raw activity.** `scripts/gen_hier_browser.py` writes the atlas
  browser with raw window titles (`top_windows`) and, in the Chinese page, raw activity snippets;
  run `python tools/sanitize_atlas_html.py outputs/html/atlas_browser_*.html` before sharing
  those pages. `scripts/regen_pattern_review_viz.py`, `scripts/gen_human_audit.py`, and
  `scripts/audit_names_llm.py` write review pages under `research/` that show member contexts
  verbatim; the sanitizer does not cover them, so keep them internal.
- **Intermediate files quote raw contexts**: internal `pattern_cards.json` (`exemplars`,
  `contexts_rich`), `_case_dump.txt` from `gen_appendix_assets.py`, card context dumps from
  `_dump_card48.py`, audit reports, and the per-sample prediction JSONL files (they contain the
  LLM's generated queries). Keep `outputs/` and `research/` out of version control (see the
  repository `.gitignore`).
- **Generated tables print application names** from your data; generalize niche tools before
  publishing them, as the public appendix does.

## Changes from the review-stage code supplement

- De-anonymized README with authors, citation, license, and the camera-ready result mapping.
- Codebook: English names replaced by the appendix wording; ten names generalized; added
  `name_generalized`; numbers unchanged.
- Figure scripts: privacy-generalized card names (`gen_appendix_assets.py`) and example window
  text (`gen_mechanism_fig.py`); SIMPL in user-facing strings; camera-ready corpus labels
  (13,251 de-overlapped events) and L1–L5; release-relative paths; added
  `gen_camera_small_figs.py`.
- Scripts: no link from pseudonyms to internal volunteer IDs; private data folder names
  replaced by `SIMPL_DATA_ROOT`; `gen_hier_browser.py` writes to `outputs/html/`; added
  `tools/sanitize_atlas_html.py`; fixed two `argparse` help strings that broke `--help`.

## License

Code: MIT ([`LICENSE`](../LICENSE)). Codebook `data/codebook_K64_cards.json`: CC BY 4.0
([`DATA_LICENSE.md`](../DATA_LICENSE.md)). ProAgentBench is distributed by its authors under its
own terms and is not covered by either license.

## Citation

```bibtex
@inproceedings{cao2027mining,
  title     = {Mining Sparse Intent Prototypes from Desktop Activity for Proactive Agent Intervention},
  author    = {Cao, Tingyu and Tang, Yuanbo and Tang, Yan and Hu, Keer and Tang, Huaze and Li, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {41},
  pages     = {TBD},
  year      = {2027}
}
```
