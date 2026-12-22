"""Error analysis for the fine-tuned T5 model on the dev set.

Run from the project folder:   python src/error_analysis.py
(needs data/ and results/t5_ft_experiment_dev.sql; takes a few minutes, no GPU)

1. Runs every predicted query and every correct query on the flight database.
2. Marks a query as wrong if the two return different sets of rows (like Record EM).
3. Puts each wrong query into exactly one category, checking in this order:
   does it run? -> are the constants (names/codes, times, dates) the same? -> are the tables the same?
"""
import re
import sqlite3
import time
from collections import Counter, defaultdict

DB = "data/flight_database.db"
gold = [l.strip() for l in open("data/dev.sql")]
pred = [l.rstrip("\n") for l in open("results/t5_ft_experiment_dev.sql")]
questions = [l.strip() for l in open("data/dev.nl")]
assert len(gold) == len(pred) == len(questions)


def run(query, limit_secs=20):
    """Execute one query; return (set of rows, error message or '')."""
    conn = sqlite3.connect(DB)
    start = time.time()
    conn.set_progress_handler(lambda: 1 if time.time() - start > limit_secs else 0, 10000)
    try:
        rows, err = set(conn.execute(query).fetchall()), ""
    except Exception as e:
        rows, err = set(), f"{type(e).__name__}: {e}"
    conn.close()
    return rows, err


constants = lambda q: Counter(re.findall(r"'[^']*'|\b\d+\b", q))      # quoted strings and numbers
tables = lambda q: Counter(re.findall(r"\b([a-z_]+) [a-z_]+_\d+\b", q.split("WHERE")[0]))
dates = lambda q: re.findall(r"(year|month_number|day_number) = (\d+)", q)
times = lambda q: re.findall(r"(departure_time|arrival_time)\s*(<=|>=|<|>|=)\s*(\d+)", q)

categories = defaultdict(list)
n_rec_ok = n_sql_ok = n_errors = 0
lt_total = lt_wrong = 0

for i, (g, p) in enumerate(zip(gold, pred)):
    g_rows, _ = run(g)
    p_rows, p_err = run(p)
    n_errors += bool(p_err)
    n_sql_ok += g == p
    if "<" in g:
        lt_total += 1
    if g_rows == p_rows:
        n_rec_ok += 1
        if g != p:
            categories["Correct rows, different SQL text (not an error)"].append(i)
        continue
    if "<" in g:
        lt_wrong += 1
    if p_err:
        if p.count("(") != p.count(")"):
            cat = "Syntax error: unbalanced parentheses"
        else:
            cat = "Other execution error (bad column name / too slow)"
    elif constants(g) != constants(p):
        if "'ASD'" in g:
            cat = "Reference answer is a placeholder query ('ASD')"
        elif dates(g) != dates(p):
            cat = "Wrong date"
        elif times(g) != times(p):
            cat = "Wrong time value"
        else:
            cat = "Wrong name or code"
    elif tables(g) != tables(p):
        cat = "Wrong table"
    else:
        cat = "Other"
    categories[cat].append((i, p_err))

N = len(gold)
print(f"Sanity check vs. official metrics: Record EM {n_rec_ok}/{N} = {100*n_rec_ok/N:.2f}%, "
      f"SQL EM {n_sql_ok}/{N} = {100*n_sql_ok/N:.2f}%, SQL errors {n_errors}/{N} = {100*n_errors/N:.2f}%")
n_wrong = N - n_rec_ok
print(f"\nQueries with wrong rows: {n_wrong}/{N} ({100*n_wrong/N:.1f}%)\n")

for cat, items in sorted(categories.items(), key=lambda kv: -len(kv[1])):
    print(f"=== {cat}: {len(items)}/{N}")
    if cat.startswith("Correct rows"):
        continue
    i, err = items[0]
    print(f"  example question : {questions[i]}")
    if err:
        print(f"  error message    : {err[:100]}")
    else:
        diff_g = dict(constants(gold[i]) - constants(pred[i]))
        diff_p = dict(constants(pred[i]) - constants(gold[i]))
        print(f"  only in correct  : {diff_g or dict(tables(gold[i]) - tables(pred[i]))}")
        print(f"  only in predicted: {diff_p or dict(tables(pred[i]) - tables(gold[i]))}")
    print()

print(f"Queries containing '<': {lt_wrong}/{lt_total} have wrong rows "
      f"({100*lt_wrong/lt_total:.0f}%, vs. {100*n_wrong/N:.0f}% overall)")