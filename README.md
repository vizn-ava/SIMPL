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
- **Code and codebook:** coming soon.
- **arXiv extended version:** coming soon.

## Citation

```bibtex
@inproceedings{cao2027mining,
  title     = {Mining Sparse Intent Prototypes from Desktop Activity for Proactive Agent Intervention},
  author    = {Cao, Tingyu and Tang, Yuanbo and Tang, Yan and Hu, Keer and Tang, Huaze and Li, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {41},
  year      = {2027}
}
```
