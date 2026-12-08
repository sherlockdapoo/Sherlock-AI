# Sherlock AI — public conversation dataset research

Research date: 2026-12-08  
Scope: **normal English conversation and instruction-following only. No maths problems or maths task families.**

This document records candidate sources, their published licences, the kind of data they contain, and the checks required before any rows are accepted into Sherlock AI.

## Important status

**The public datasets have been researched but have not yet been merged into Sherlock's training files.** The current repository still contains the older mixed curriculum. This research branch does not change the active loader, website, tokenizer, model, or browser checkpoints.

A public download link is not the same as public-domain content. Each source has its own licence and attribution requirements. A combined corpus must preserve source-level provenance; it must not be labelled with one blanket licence unless a proper compatibility review supports that.

## Candidate sources

| Source | Approximate published size | Published licence | What it offers | Current decision |
|---|---:|---|---|---|
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | 10,364 ready conversation trees / 88,838 ready messages | Apache License 2.0 | Human-written assistant conversations, message trees, response ratings/labels | **High priority.** Use English-only ready messages; preserve tree structure while constructing prompt/response examples. |
| [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Dataset card lists about 100K–1M items; repository includes message/tree exports | Apache License 2.0 | Further human-written multi-turn assistant conversations | **High priority after schema audit.** Filter English and non-spam/non-deleted content; check overlap with OASST1. |
| [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 15,011 instruction records | Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0) | Human-created instructions and responses: brainstorming, open QA, writing, explanations, summarisation and more | **High priority, filtered.** Remove maths-related records; keep attribution and share-alike obligations visible. |
| [Synthetic Online Conversations (SOC-2508)](https://huggingface.co/datasets/marcodsn/SOC-2508) | 1,180+ synthetic multi-turn conversations | Creative Commons Attribution 4.0 (CC BY 4.0) | Persona-based online chats with varied styles, follow-ups and conversational imperfections | **Supplement only.** Synthetic peer-to-peer dialogue, not assistant instruction data; remove simulated media tags and reject unnatural, unsafe or incoherent exchanges. |
| [ProsocialDialog](https://huggingface.co/datasets/allenai/prosocial-dialog) | Repository lists train, validation and test JSON files (117 MB total) | Creative Commons Attribution 4.0 (CC BY 4.0) | English dialogue examples about helpful and socially appropriate responses | **High priority for a small, carefully filtered subset.** Inspect context/response alignment and exclude unsafe or unsuitable material. |
| [NVIDIA HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer) | Repository lists training and validation JSONL files (16.9 MB total) | Creative Commons Attribution 4.0 (CC BY 4.0) | Assistant prompt/response examples with human ratings for helpfulness, correctness, coherence, complexity and verbosity | **High priority for quality filtering.** Prefer responses with strong helpfulness, correctness and coherence ratings; do not treat ratings as proof of factual accuracy. |
| [Claire English Dialogue Dataset — CC BY-SA subset](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-CC-BY-SA) | 466,391 conversations / about 6.4 million turns | Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0), with source-level conditions retained | Large English transcripts from meetings, interviews, broadcasts and other dialogue sources | **Research only for now.** It is not uniformly assistant-style conversation; the original sources have individual conditions and need separate review. Use the CC BY-SA subset, not the mixed-licence original corpus, if reconsidered. |

### Sources not selected for the first combined corpus

- [DailyDialog](https://huggingface.co/datasets/roskoN/dailydialog) is labelled CC BY-NC-SA 4.0. The NonCommercial condition makes it unsuitable for a general-purpose release without a separate legal decision.
- [EmpatheticDialogues](https://huggingface.co/datasets/facebook/empathetic_dialogues) is labelled CC BY-NC 4.0. It is not included in the first selection because of the NonCommercial condition.
- [WildChat](https://huggingface.co/datasets/allenai/WildChat) contains real user-to-chatbot conversations and needs substantial privacy, personal-data, safety and licence review. It is not approved for import.
- Large mixed-source corpora are not accepted just because the overall dataset card shows a permissive licence. Every underlying source and its terms must be checked.

## How the combined Sherlock corpus should be built

The intended result is **one conversation-only training corpus**, assembled from approved sources after filtering. It should not be a blind concatenation of downloaded files.

1. Read each source's own data card, licence file, split definitions and schema.
2. Use training splits for training only. Keep validation and test material held out; never mix source test rows into training.
3. Convert each source into Sherlock's expected prompt/answer structure while retaining the original source ID and licence in a separate manifest.
4. Keep English examples only.
5. Exclude all maths questions, worked calculations, arithmetic exercises, percentage questions, unit conversions, number sequences and maths tutoring.
6. Remove empty, malformed, truncated, corrupted or non-conversational records.
7. Reject prompt/response pairs that are unrelated, contradictory, nonsensical, duplicated, or clearly mismatched.
8. Detect exact duplicates and normalised near-duplicates across every source, not just within each source.
9. Detect repeated templates and conflicting answers to the same prompt. A large row count must not hide a tiny number of repeated patterns.
10. Filter spam, deleted content, unsafe material, personal contact details, private identifiers and simulated media/markup that Sherlock cannot interpret.
11. For HelpSteer, use quality ratings as a filter signal, not as a guarantee that the response is true.
12. Split by conversation/tree or source group before any augmentation. Keep validation examples independent from training prompts and templates.
13. Produce a machine-readable audit report with accepted and rejected counts by source and rejection reason.
14. Keep the corpus compact enough for browser-based training on an iPad. Do not bundle multi-gigabyte source archives into the website.

## Bad-conversation checks

A row should be rejected or sent for manual review if it has any of these problems:

- Missing user or assistant text.
- Broken role order or an assistant reply with no preceding user turn.
- Repeated identical prompts paired with different unrelated answers.
- Exact or near-duplicate prompt/answer pairs.
- Very short filler replies that provide no useful training signal.
- Long, repetitive, incoherent or abruptly truncated text.
- Boilerplate, prompt injection, role labels or markup leaked into the actual answer.
- Maths content, even if it appears inside an otherwise conversational example.
- Unsafe, explicit, privacy-invasive or otherwise unsuitable content.
- Unverifiable claims presented as facts, or answers that plainly do not address the prompt.

Automated filters can find many problems but cannot reliably judge every answer. The audit must report what was checked automatically and what still needs human review; it must not claim that every retained answer is factually correct.

## Licence and attribution rules

- **Apache 2.0:** retain copyright and licence notices, include any required NOTICE material, and record modifications where applicable.
- **CC BY 4.0:** provide appropriate credit, a link to the licence, and an indication of changes.
- **CC BY-SA 3.0 / 4.0:** provide attribution and track the share-alike obligations for adaptations. Do not silently relicense those rows under a different licence.
- **Mixed-source collections:** preserve each row's source and source licence. A dataset-level label does not erase upstream terms.
- Keep source cards, original licence files, dataset revision/commit IDs, download dates, checksums and attribution text in the project manifest.

## Sherlock compatibility and protected files

The existing active training files and browser checkpoints must remain available as rollback. A conversation-only curriculum would use a new dataset revision and a separate checkpoint namespace because changing the corpus changes tokenizer coverage and training targets.

This research document does not activate a new curriculum. Before activation, the importer and quality audit must be run, the final file counts and byte sizes must be recorded, the loader's expected format and limits must be tested, and the new dataset must be validated independently.

## References

- OpenAssistant paper: https://arxiv.org/abs/2304.07327
- ProsocialDialog paper: https://arxiv.org/abs/2205.12688
- HelpSteer paper: https://arxiv.org/abs/2311.09528
- Dolly announcement and licence information: https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm
- SOC dataset description and known limitations: https://huggingface.co/blog/marcodsn/soc-2508
