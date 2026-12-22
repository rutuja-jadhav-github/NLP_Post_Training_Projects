# NLP Post-Training Projects

Fine-tuning pre-trained language models to specific tasks, completed during my MS in Data Science at NYU (DS-GA 1011, Natural Language Processing, Fall 2026).

## Main project

### [Can DPO Improve Numerical Reasoning over SFT?](Qwen_DPO_FinQA/)

My final project for the course: an independent project that I designed and carried out end to end.
I fine-tuned **Qwen3-0.6B** on **FinQA** (questions about financial reports, answered by writing a short
program), then applied **DPO** using the model's own correct and incorrect sampled answers as preference
pairs, comparing pairs built from questions the model had already seen with pairs from unseen questions.
The models are evaluated on program, execution and answer accuracy (with McNemar's test), along with
how far each DPO model drifts from the SFT model (KL divergence).

📄 **[Read the full report (PDF)](https://rutuja-jadhav-github.github.io/NLP_Post_Training_Projects/Qwen_DPO_FinQA/rdj2033_Rutuja_NLP_Final_Fall2026.pdf)**

## Course assignment projects

These two projects were parts of a course assignment, for which a starter codebase (data loading,
evaluation and metric code) was provided. I implemented the key components listed below.

### [BERT robustness to typos](BERT_SFT_with_typos_Movies/)

Fine-tuning `bert-base-cased` for IMDB sentiment classification, stress-testing it with realistic typos,
and recovering accuracy with data augmentation.
- **I implemented:** the fine-tuning loop, a typo transformation (keyboard-neighbour substitutions,
  insertions, deletions and swaps), and the augmented-training pipeline.
- **Results:** 93.1% accuracy on clean reviews → 88.8% with typos → 90.8% after augmentation.

### [T5 text-to-SQL on flight questions](T5_SFT_Text_to_SQL_Flights/)

Fine-tuning T5-small to translate English flight questions into SQL, evaluated by executing the
generated queries on a database.
- **I implemented:** the data processing and tokenization, generation-based evaluation and test
  inference, and model initialization and checkpointing. I also found and fixed two silent tokenization
  bugs (T5 cannot produce `<`; default decoding changed SQL spacing), verified the fixes with a
  round-trip test, and ran ablations and an error analysis.
- **Results:** Record F1 of 81.9 on dev and 76.4 on test.

Each project folder has its own README with the method, results and instructions to run it.
