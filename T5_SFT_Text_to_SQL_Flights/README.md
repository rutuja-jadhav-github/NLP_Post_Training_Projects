# T5 text-to-SQL on flight questions


Fine-tuning T5-small to translate English questions about flights into SQL, and evaluating it by
running the generated SQL on a flight database. Originally built as an assignment for NYU DS-GA 1011
(Natural Language Processing), Fall 2026.

**Headline results:** dev Record F1 **81.86**, test Record F1 **76.43**. Along the way, I found two
silent bugs in the tokenization pipeline (one made `<` disappear from every generated query), fixed
them, verified the fix with a round-trip test, and measured its effect with an ablation.

## 1. The task

The input is a question a traveller might type; the output is a SQL query; the answer is whatever
rows that query returns from the flight database (SQLite, 25 tables).

```
"what flights from atlanta to toronto"
        │  fine-tuned T5-small
        ▼
SELECT DISTINCT flight_1.flight_id
FROM flight flight_1 , airport_service airport_service_1 , city city_1 ,
     airport_service airport_service_2 , city city_2
WHERE flight_1.from_airport = airport_service_1.airport_code
  AND airport_service_1.city_code = city_1.city_code AND city_1.city_name = 'ATLANTA'
  AND flight_1.to_airport = airport_service_2.airport_code
  AND airport_service_2.city_code = city_2.city_code AND city_2.city_name = 'TORONTO'
        │  executed on flight_database.db
        ▼
the ids of all flights from Atlanta to Toronto
```
(A training example, with line breaks added for readability.)

The queries are long and highly structured: questions average **18 tokens**, while SQL queries average
**217 tokens** (up to 511), measured with the T5 tokenizer.

| Split | Examples | Correct SQL available? |
|---|---|---|
| Train | 4,225 | yes |
| Dev | 466 | yes |
| Test | 432 | no (hidden; scored by the course autograder) |

## 2. Model and fine-tuning

**Model.** `google-t5/t5-small` (about 60M parameters): a 6-layer encoder reads the question, and a
6-layer decoder writes the SQL one token at a time, attending to the encoder's output through
cross-attention. Encoder and decoder share one 32k-token vocabulary. All parameters are fine-tuned.

**Inputs and targets** (`src/load_data.py`).
- The question and the SQL are tokenized with the same T5 tokenizer, which appends the end token `</s>`.
- **Decoder input = target shifted right by one**, starting with T5's decoder start token (pad, id 0):

  ```
  decoder input :  <pad>   SELECT   DISTINCT  ...  )
  target        :  SELECT  DISTINCT flight_1  ...  </s>
  ```
  At every position, the decoder sees the correct previous tokens and predicts the next one
  (teacher forcing), so all positions are trained in parallel; the causal mask stops it seeing ahead.
- Batches use **dynamic padding** (padded only to the longest sequence in the batch), and the loss is
  cross-entropy over real target tokens only (padding is excluded).

**Training settings.** AdamW, learning rate 5e-4, weight decay 0.01 (not applied to LayerNorm
weights or biases), cosine schedule with 1 warmup epoch, batch size 16, up to 20 epochs with early
stopping (patience 4) on dev Record F1. The checkpoint with the best dev Record F1 is kept (epoch 16).
Trained on one NVIDIA RTX 4090, about 3 minutes per epoch.

**Generation.** At evaluation time there is no correct SQL to feed in, so the model generates
greedily from the start token until it writes `</s>` (maximum 512 tokens, enough for the longest
training query).

## 3. Evaluation

Two different SQL queries can return the same rows, so comparing query text alone is too strict.
Every generated query is **executed on the database**, and its rows are compared with the rows of
the correct query.

| Metric | Per query | |
|---|---|---|
| **Record F1** | F1 between the returned rows and the correct rows (precision: share of returned rows that are correct; recall: share of correct rows returned) | main metric |
| **Record EM** | 1 if the two sets of rows are identical, else 0 | |
| **SQL EM** | 1 if the query text is identical to the reference, else 0 | strictest |
| **SQL error rate** | share of generated queries that fail to run | |

Each metric is averaged over all queries. Record F1 is always at least Record EM: an exact match
scores 1 on both, and F1 also gives partial credit for near misses.

## 4. Two hidden problems: how I found and fixed them

### Problem 1: T5 cannot write `<`

**How I found it.** Before training, I tokenized and decoded a few SQL fragments to check that they
survive the trip through the tokenizer:

| Input | Token ids | Decoded |
|---|---|---|
| `a < 1200` | `3, 9, 3, 2, 209, 3632, 1` | `a  1200` (the `<` is gone) |
| `a <= 1200` | `3, 9, 3, 2, 2423, 209, 3632, 1` | `a = 1200` (the meaning changes) |
| `a > 1200` | `3, 9, 2490, 209, 3632, 1` | `a > 1200` |

T5's vocabulary has no token for `<`, so it becomes `<unk>` (id 2), which is deleted on decoding.
A query with `<` would crash, and one with `<=` would silently ask for `=`. This affects
**393 / 4,225** training and **45 / 466** dev queries.

**Fix.** Before tokenizing the SQL targets, `<` is replaced with the placeholder word `LESSTHAN`
(checked to appear nowhere in the data). The model learns to write `LESSTHAN`, and every generated
query is converted back to `<` before it is executed.

### Problem 2: the decoder silently changed spacing

**How I found it: a round-trip test.** To check that my pre- and post-processing never damage a
*correct* answer, I sent all 4,225 correct training queries through the full pipeline without the
model (placeholder → tokenize → decode → restore `<`) and compared each result with the original.
The question this answers: *if the model's tokens were perfect, would the final SQL be exactly right?*

The first run failed for **4,014 / 4,225** queries, far more than the 393 that contain `<`. The cause
was unrelated to `<`: Hugging Face's default decoding "tidies" English-style spacing, removing the
space before commas (`flight_1 , airport` → `flight_1, airport`). The database does not care, but SQL
EM compares exact text, so even perfect predictions would have scored close to 0.

**Fix.** Decode with `clean_up_tokenization_spaces=False`. After both fixes, the round trip
reproduces **4,225 / 4,225** training queries exactly, so any remaining errors are the model's own.

## 5. Results

Dev set (466 queries), best checkpoint of each run:

| Run | Record F1 | Record EM | SQL EM | SQL errors |
|---|---|---|---|---|
| **Final model** | **81.86** | **79.83** | **65.67** | **8.37%** |
| Ablation: without the `<` placeholder | 79.75 | 78.11 | 62.66 | 11.37% |
| Ablation: learning rate 1e-4 instead of 5e-4 | 57.21 | 48.07 | 32.40 | 22.96% |

Test set (432 queries, scored by the course autograder): **Record F1 76.43**, Record EM 74.54,
SQL errors 50 / 432 (11.6%).

**What the ablations show** (each changes exactly one thing from the final model):
- **Without the placeholder**, Record F1 drops by 2.1 points and SQL errors rise by 3 points,
  consistent with about 10% of dev queries (45 / 466) containing `<`. Its dev loss (0.0213) is about the same
  as the final model's (0.0218): predicting `<unk>` correctly still counts as correct for the loss, so
  the damage only shows up once the SQL is decoded and executed.
- **With a 5× lower learning rate**, the model has not converged after 20 epochs: dev loss is about
  3× higher and nearly a quarter of its queries fail to run.

The gap between dev (81.86) and test (76.43) is expected, since the checkpoint was selected on dev.

## 6. Error analysis

**How.** `src/error_analysis.py` runs every predicted and every correct dev query on the database and
marks a prediction wrong if it returns different rows. **94 / 466** queries (20.2%) are wrong. Each one
is then placed in exactly one category by comparing the predicted and correct SQL in order: does it
run (and are its parentheses balanced)? → are the constants the same (quoted names and codes, times,
dates)? → are the tables the same? Because each query is counted once, the categories add up to 94.

**What I found:**

| Error type | Count | Example |
|---|---|---|
| Syntax error: unbalanced parentheses | 28 | *"flights and prices from la to charlotte for monday morning"*: the query ends with an unclosed `(` (`incomplete input`) |
| Wrong name or code | 25 | *"what does iah mean"*: airport code `'IAP'` instead of `'IAH'` |
| Wrong time value | 17 | *"arriving in baltimore ... at about 4 o'clock"*: `1630` instead of `1530` |
| Wrong table | 6 | *"what is ord"*: looks in `airline` instead of `airport` |
| Other execution errors | 6 | mostly columns that don't exist in the referenced table (e.g. `no such column: airport_service_1.airport_code`) |
| Wrong date | 3 | relative dates such as "today" |
| Reference query is a placeholder | 3 | the dataset's correct answer is a dummy query that returns nothing |
| Other | 6 | |
| **Total** | **94** | |

- **Most errors are small and local**: the structure of the query is right, but one constant (a code,
  a time) or the bracket nesting of a long query is off.
- **Queries with `<` are still the hardest**: 25 of the 45 dev queries containing `<` are wrong (56%,
  against 20% overall). The placeholder made them possible to write, but comparison-heavy queries
  remain difficult.
- **66 queries return the correct rows with differently written SQL**, which is why SQL EM (65.67) is
  much lower than Record EM (79.83).

## Data

The data is the **ATIS** flight-booking text-to-SQL dataset, in the standardized form from
[text2sql-data](https://github.com/jkkummerfeld/text2sql-data) (Finegan-Dollak et al., 2018,
*Improving Text-to-SQL Evaluation Methodology*), as split and packaged for the course.
It is **not included in this repository**. To reproduce the results, place these files in `data/`:

```
data/train.nl   data/train.sql   data/dev.nl   data/dev.sql   data/test.nl
data/flight_database.db          data/flight_database.schema
```

Included here: the model's generated dev and test SQL (`results/`) and the training logs (`logs/`).
The trained checkpoint (about 230 MB) is not included.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Python ≤ 3.11 is required for torch 2.1.2
pip install -r requirements.txt

bash run_t5.sh                    # final model (NVIDIA GPU)
bash run_ablations.sh             # the two ablations, one after the other
python src/error_analysis.py      # error analysis of the dev predictions (CPU, a few minutes)
```

`google-t5/t5-small` is downloaded automatically from the Hugging Face Hub. The records of the
correct dev queries are computed once and cached in `records/ground_truth_dev.pkl`.

## Project structure

```
src/load_data.py        tokenization, '<' placeholder, shift-right decoder inputs, dynamic padding
src/t5_utils.py         model initialization, AdamW + scheduler, checkpoint saving and loading
src/train_t5.py         training loop, dev evaluation (loss + generation + metrics), test inference
src/utils.py            executing SQL on the database; SQL EM, Record EM, Record F1
src/error_analysis.py   dev-set error categories and counts
results/                generated SQL for dev (466 lines) and test (432 lines)
logs/                   final_run.log, ablation_no_placeholder.log, ablation_lr1e-4.log
run_t5.sh, run_ablations.sh
```

## Credits

The training loop, the outer training/early-stopping loop, the optimizer and scheduler setup, and the
SQL execution and metric helpers are adapted from the NYU DS-GA 1011 (Fall 2026) course starter code.
The data processing (including the `<` placeholder), dev evaluation and test inference, model
initialization and checkpointing, the round-trip check, the ablations and the error analysis are my own.
