# Mining Sparse Intent Prototypes from Desktop Activity for Proactive Agent Intervention

**Tingyu Cao**<sup>1\*</sup>, **Yuanbo Tang**<sup>1\*</sup>, Yan Tang<sup>1</sup>, Keer Hu<sup>2</sup>, Huaze Tang<sup>1</sup>, Yang Li<sup>3†</sup>

<sup>1</sup> Tsinghua Shenzhen International Graduate School, Tsinghua University, Shenzhen, China  
<sup>2</sup> Tiantong Storm Technology Co. Ltd., Shenzhen, China  
<sup>3</sup> The Chinese University of Hong Kong, Shenzhen, China

<sup>\*</sup> Equal contribution. <sup>†</sup> Corresponding author.

**AAAI-27 (Main Technical Track)**

## Abstract

Most LLM agents remain reactive: they act only after an explicit instruction. A proactive agent must instead decide, before the user asks, both when to intervene (When-to-Assist) and what help to provide (What-to-Assist), and a mistimed intervention is itself disruptive. Existing methods reason directly from screen text, application histories, or retrieved episodes, and lack a situational representation that serves prediction and auditing at once. We introduce Simplex Info-Max Prototype Learning (SIMPL), a dictionary learner that represents desktop context as a normalized mixture over a few nameable *intent prototypes*: recurring situations organized around a goal that persists over a short activity history. Prototype structure and names are learnable from unlabeled activity; given a labeled training fold, we attach per-prototype help rates and intent distributions, and may shape the dictionary with an optional When-label term. On ProAgentBench, the default λ<sub>cal</sub> = 0.3 configuration injects high-weight prototypes and an activity-calibrated help score into a single LLM call, raising When accuracy from 67.3% to **88.4%**, ahead of six protocol-matched memory baselines. What-to-Assist relies mainly on the current context and still trails instance memories. Explicit prototypes therefore improve the When decision and make its base prior decomposable card by card.

## Resources

- **Technical appendix (PDF):** [appendix/Appendix_AAAI27_46418.pdf](appendix/Appendix_AAAI27_46418.pdf). AAAI proceedings do not include supplementary material, so the appendix cited in the paper (Appendices A–N) is published here. It is a privacy-reviewed public version; Appendix N lists what was generalized.
- **Code and codebook:** [code/](code/). The full code framework used in the paper, plus the released K=64 prototype codebook ([code/data/codebook_K64_cards.json](code/data/codebook_K64_cards.json)). See [code/README.md](code/README.md) for the layout, the paper-to-code naming map, and which script produces each table and figure.
- **arXiv extended version:** coming soon.

## Code

This release provides the full code framework used in the paper. It is not packaged for one-click reproduction: data paths are placeholders (`<PROJECT_ROOT>`, `SIMPL_DATA_ROOT`), the original LLM snapshot (`qwen3-max-2025-09-23`) is retired, and private volunteer data are not released.

- **Without any data**, `python code/figure_scripts/gen_camera_small_figs.py` regenerates Figure 3 from the released codebook, and Figure 4 and the appendix LOUO figure from their reported numbers.
- **With ProAgentBench** ([arXiv:2602.04482](https://arxiv.org/abs/2602.04482); obtain it from its official release under its own terms) and a DashScope API key, the benchmark-side pipeline can be re-run: embedding, SIMPL training, card mining, the six memory baselines, and the single-call evaluation.
- **The volunteer activity corpus is not released**, so the raw-stream experiments (the 16 × 256 hierarchy, transfer, Figure 2(c)) cannot be re-run from this repository. Some scripts write HTML pages or intermediate files that quote raw activity when run on private data; [code/README.md](code/README.md) lists them and `code/tools/sanitize_atlas_html.py` scrubs the atlas-browser pages.
- **Not included in v1:** the runs on `qwen3.7-max-2026-06-08` from the author response (appendix Table 22, the same-channel dense probe), the user-clustered bootstrap, trained checkpoints, and per-sample prediction records.

## License

Code: [MIT](LICENSE). Codebook: [CC BY 4.0](DATA_LICENSE.md). ProAgentBench is distributed by its authors under its own terms. The technical appendix PDF is not covered by either license.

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
