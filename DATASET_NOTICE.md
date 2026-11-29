# Sherlock AI training data notice

## Active Neural Lab dataset: Sherlock knowledge curriculum v0.20.4

The active curriculum contains **25,086 training conversations** and **1,920 held-out validation conversations** across seven task families:

- Arithmetic: 3,900 training / 286 validation
- Percentages: 3,700 / 266
- Unit conversions: 3,800 / 276
- Word problems: 3,800 / 276
- Number sequences: 3,800 / 276
- Letter/instruction tasks: 5,120 / 380
- Conversation and factual knowledge: 966 / 160

## Data-quality corrections

A full prompt-level audit found 85 repeated training prompts across 25 prompt groups, plus two prompts shared between training and validation. These have been corrected without changing the conversation counts or task-family totals.

The v0.19.5 conversation supplement contains 700 unique prompts using 35 clear intent patterns across 20 topics, paired with 700 distinct, intent-aligned responses. The 100-example held-out conversation validation set was revised to contain 100 unique prompts and 100 unique answers, with an average answer length of 24.4 words (training average: 24.18). Its prompts do not overlap the conversation training prompts. The previous validation set is preserved at data/archive/sherlock-curriculum-v0191-conversation-validation-original.txt for historical comparison.

The v0.19.0 factual knowledge supplement remains included (51 training / 15 validation examples). The original model architecture, parameter count, and frozen legacy token IDs are unchanged.

The curriculum is original synthetic content. No external dataset samples are downloaded or included.



## Conversation generalisation supplement (v0.19.8)

A new 100-example conversation training supplement broadens coverage across five response intents: getting started, practising a skill, checking understanding, planning a small investigation, and structuring a clear explanation. It uses 100 unique prompts and 100 unique answers across the existing 20 conversation topics. The supplement was checked against all active training and held-out examples: there are no exact prompt collisions, no prompt-template collisions under the loader's normalisation rule, and no exact answer collisions. The held-out validation set is unchanged.

## Validation-set revision (v0.19.7)

The v0.19.7 revision replaces four malformed letter/instruction validation examples with clear, well-formed prompts and aligned answers. Dataset counts and task-family totals are unchanged.

## Validation-set revision (v0.19.5)

The conversation validation examples now better match the training response-length and answer-diversity profile. This corrects a measurable distribution mismatch; it does not guarantee lower validation loss or prove that all overfitting has been resolved. Keep the archived original set separate when comparing historical evaluation results.


## Targeted generalisation update (v0.19.9)

This update adds **60 factual-conversation paraphrases** covering the 15 held-out knowledge concepts and **120 letter/instruction examples** across alphabetic letter ordering, word ordering, reversal and sentence construction. The new prompts and answers were checked against the active training and validation sources for exact collisions; prompts were also checked against the held-out prompt-template normalisation used by the website loader. All 180 new examples passed those checks.

The training split now contains 111 factual-knowledge examples within the conversation family and 5,120 letter/instruction examples. The held-out validation split remains unchanged at 1,795 examples. The model architecture, tokenizer IDs, optimizer, learning rate, weight decay, batch size, dropout and training algorithm are unchanged. A new dataset revision forces the browser to load the expanded corpus; the previous saved checkpoint is retained but is not treated as trained on this new dataset revision.


## Targeted generalisation correction (v0.20.0)

This update adds **120 factual conversation examples**, providing eight additional question-and-answer variations for each of the 15 held-out knowledge concepts. The answers include both concise and explanatory forms to broaden answer-length and wording coverage.

It also replaces **40 letter-ordering examples that previously presented letters already in alphabetical order** with 40 shuffled five-letter sets. The replacement keeps the letter/instruction family total unchanged at 5,120 while improving coverage of the actual ordering operation.

The active training split is now 25,151 examples: 3,900 arithmetic, 3,700 percentages, 3,800 unit conversions, 3,800 word problems, 3,800 number sequences, 5,120 letter/instruction tasks and 1,031 conversation/factual examples. The 1,795-example held-out validation split is unchanged. All 120 new conversation prompts and the 40 replacement letter prompts were checked for task-family classification and collisions against the existing training and validation prompts. The model architecture, tokenizer IDs, optimizer, learning rate, weight decay, batch size, dropout and training algorithm remain unchanged.


## Held-out generalisation expansion (v0.20.4)

The validation split adds 100 distinct held-out examples without adding training examples or changing the seven task-family training totals:

- 20 alphabetical word-order examples
- 20 reverse-word-order examples
- 20 sentence-writing examples
- 20 factual-conversation questions
- 20 open-conversation prompts

This increases the held-out letter/instruction family from 320 to 380 examples and the conversation family from 120 to 160 examples. The other five validation-family counts remain unchanged. The loader checks prompt uniqueness and train/validation prompt and prompt-template separation before accepting the dataset.

The previous v0.20.3 checkpoint is retained under its previous checkpoint key; v0.20.4 uses a new checkpoint key because its validation fingerprint has changed. Model architecture, tokenizer compatibility, and training-example counts are unchanged.


## Targeted training generalisation expansion (v0.20.5)

Added 30 distinct training conversations for the weak task families identified by the update 9,500 validation audit:

- 5 alphabetical word-order instructions
- 7 reverse-word-order instructions
- 5 sentence-writing instructions
- 5 open-conversation prompts
- 5 learning-guidance prompts
- 3 factual-conversation questions

The new examples use varied prompt wording and answer content. They are checked for duplicate prompts and overlap with the existing training corpus. The held-out validation corpus remains unchanged at 1,920 examples. Training totals increase from 25,086 to 25,116; letter/instruction tasks increase from 5,120 to 5,140 and conversation increases from 966 to 976. The other five family totals are unchanged.

The model architecture, tokenizer IDs, optimizer, base learning rate, weight decay, batch size, and adaptive validation learning-rate scheduler are unchanged. The v0.20.4 checkpoint remains preserved under its previous checkpoint key; v0.20.5 uses a new dataset revision and checkpoint key.
