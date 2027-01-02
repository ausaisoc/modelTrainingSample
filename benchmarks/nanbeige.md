# Nanbeige4.3-3B reference results

The [Nanbeige model card, sections 3.1 and 3.3](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/README.md) reports the following scores for the original model. These measurements come from the publisher. An empty cell means that section lists no score for that mode. The units are percentages except for YC-Bench, which reports US dollars.

The publisher reports 50.67 across the main suite excluding YC-Bench. On the 19 tasks with results for both modes, it reports 43.42 with thinking enabled and 32.96 with thinking disabled. Those averages use different task sets.

We did not run V2.1 in the publisher’s agent environments or reproduce the published thinking protocol. Our [matched tests](v2.1-inference.md) run both models under the same local settings. They include a short-answer AIME 2026 check with a different token limit. Comparing its score directly with 95.08 would confound the decoding method and the model.

| Task | Thinking | Thinking disabled |
|---|---:|---:|
| Terminal-Bench 2.1 | 68.57 |  |
| Terminal-Bench 4.1 | 12.15 |  |
| SWE-Atlas-QnA | 41.10 |  |
| SWE-bench Pro | 67.85 |  |
| DeepSWE | 21.24 |  |
| NL2Repo | 39.11 |  |
| SkillsBench | 50.68 |  |
| Toolathlon-verified | 64.80 |  |
| Claw-Eval | 71.97 |  |
| AutomationBench | 57.17 |  |
| EnterpriseOps-Gym | 43.20 |  |
| ALE-CLI v1.1 | 10.30 |  |
| DeepPlanning | 35.80 |  |
| YC-Bench | $107.20 |  |
| WorkBuddy-Bench | 52.19 | 30.89 |
| WorkspaceBench Lite | 58.17 | 50.41 |
| BankerToolBench | 41.10 | 34.52 |
| OfficeQA-Pro v2 | 25.56 | 6.67 |
| SpreadsheetBench v2 | 19.70 | 11.84 |
| GDPval | 71.37 | 62.35 |
| JobBench | 16.35 | 9.19 |
| JobBench-easy | 50.53 | 42.96 |
| APEX-Agents v1.1 | 20.80 | 5.83 |
| FinFIRST | 50.79 | 28.89 |
| HarveyLAB | 10.16 | 7.07 |
| DRACO | 64.22 | 60.10 |
| BrowseComp-ZH | 54.76 | 41.81 |
| BrowseComp | 48.83 | 37.07 |
| xbench-DeepSearch-2510 | 50.62 | 36.62 |
| HLE w/ search | 44.41 | 26.93 |
| DeepResearchBench II | 40.48 | 40.66 |
| ResearchRubrics | 55.63 | 48.57 |
| FrontierFinance | 49.40 | 43.85 |
| GPQA Diamond | 89.40 |  |
| AIME 2026 | 95.08 |  |
| HMMT | 82.81 |  |
| IMO | 75.94 |  |
| LiveCodeBench v6 | 80.15 |  |
| SciCode | 42.61 |  |
| AA-LCR | 79.12 |  |
| MLCR | 72.68 |  |
