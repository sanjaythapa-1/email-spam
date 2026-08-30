"""
build_dataset.py - Merge three spam/ham CSVs into ONE training dataset that
keeps the EXACT schema of the master file, email-1.csv.

    email-1.csv  (MASTER: Category,Message)
        + spam_email_dataset.csv   (Subject,Body,Spam Label)
        + spam_ham_dataset.csv     (Unnamed: 0,label,text,label_num)
        -> final_email_dataset.csv (Category,Message)

Nothing about the master schema is hard-coded: the column names, the column
order and the label vocabulary are all DETECTED from email-1.csv at runtime and
then imposed on everything else.

Run:  python build_dataset.py
"""

import re
import sys

import pandas as pd

RANDOM_STATE = 42

MASTER_FILE = "email-1.csv"
D2_FILE = "spam_email_dataset.csv"
D3_FILE = "spam_ham_dataset.csv"
OUT_FILE = "final_email_dataset.csv"


def rule(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
# Deliberately CONSERVATIVE. URLs, digits, currency symbols, punctuation and
# spam trigger words are all KEPT - they are exactly the features TF-IDF needs.
# We only fix whitespace and line endings.

def clean_text(value):
    """Tidy whitespace/line breaks. Returns '' for anything unusable."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")   # normalise line breaks
    text = re.sub(r"[ \t ]+", " ", text)               # runs of spaces -> one
    text = re.sub(r" *\n *", "\n", text)                    # trim around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                  # cap blank-line runs
    return text.strip()


def dedup_key(value):
    """Normalised key used ONLY for duplicate detection - never written out.

    Lowercase + collapse every whitespace run to a single space. This is
    intentionally conservative: no stemming, no fuzzy/near-match, no
    punctuation stripping, so two genuinely different emails are never merged.
    """
    return re.sub(r"\s+", " ", str(value).lower()).strip()


# ---------------------------------------------------------------------------
# STEP 1 - analyse the MASTER and derive the schema everything must follow
# ---------------------------------------------------------------------------

def detect_master_schema(df):
    """Work out, from the data itself, which column is text and which is label."""
    text_col = label_col = None
    best_len = -1
    for col in df.columns:
        series = df[col].astype(str)
        n_unique, mean_len = series.nunique(), series.str.len().mean()
        # A label column: very few distinct values, all short.
        if n_unique <= 10 and mean_len < 20:
            label_col = col
        # The message column: the longest free text in the file.
        elif mean_len > best_len:
            best_len, text_col = mean_len, col
    return text_col, label_col


rule("STEP 1 - ANALYSING MASTER: " + MASTER_FILE)

master_raw = pd.read_csv(MASTER_FILE)

MASTER_COLUMNS = list(master_raw.columns)
TEXT_COL, LABEL_COL = detect_master_schema(master_raw)

print("Column names   : {}".format(MASTER_COLUMNS))
print("Column order   : {}".format(" , ".join(MASTER_COLUMNS)))
print("Number of cols : {}".format(len(MASTER_COLUMNS)))
print("Dtypes         : {}".format(dict(master_raw.dtypes.astype(str))))
print("Rows parsed    : {}".format(len(master_raw)))
print("ID / extra cols: none  (only {} columns exist)".format(len(MASTER_COLUMNS)))
print("Message column : '{}'".format(TEXT_COL))
print("Label column   : '{}'".format(LABEL_COL))
print("Missing values : {}   (NaN / empty field)".format(dict(master_raw.isna().sum())))

label_counts = master_raw[LABEL_COL].value_counts()
print("\nRaw values in '{}':".format(LABEL_COL))
for value, count in label_counts.items():
    print("    {!r:24} {}".format(value, count))

# The two most frequent values ARE the label vocabulary. Anything else is a
# corrupt row, not a class. Nothing here is assumed - it is read off the file.
VALID_LABELS = list(label_counts.head(2).index)
SPAM_LABEL = VALID_LABELS[1]
HAM_LABEL = VALID_LABELS[0]
# Confirm which of the two is spam by name where the words are recognisable.
for value in VALID_LABELS:
    if str(value).strip().lower() in ("spam", "1", "junk"):
        SPAM_LABEL = value
    elif str(value).strip().lower() in ("ham", "0", "not spam", "legit"):
        HAM_LABEL = value

print("\nLabel vocabulary detected : {}".format(VALID_LABELS))
print("    spam is represented as : {!r}".format(SPAM_LABEL))
print("    ham  is represented as : {!r}".format(HAM_LABEL))
print("Invalid label values found: {}".format(
    [v for v in label_counts.index if v not in VALID_LABELS]))


# ---------------------------------------------------------------------------
# STEP 2 - analyse the two additional datasets (no assumptions)
# ---------------------------------------------------------------------------
rule("STEP 2 - ANALYSING ADDITIONAL DATASETS")

# spam_email_dataset.csv is NOT utf-8 - it is cp1252 (smart quotes, en dashes).
# Reading it as utf-8 raises UnicodeDecodeError, so the encoding is explicit.
d2_raw = pd.read_csv(D2_FILE, encoding="cp1252")
d3_raw = pd.read_csv(D3_FILE)

print(D2_FILE)
print("    columns   : {}".format(list(d2_raw.columns)))
print("    dtypes    : {}".format(dict(d2_raw.dtypes.astype(str))))
print("    rows      : {}".format(len(d2_raw)))
print("    missing   : {}".format(dict(d2_raw.isna().sum())))
print("    labels    : {}   (1 = spam, 0 = ham)".format(
    dict(d2_raw["Spam Label"].value_counts())))
print("    encoding  : cp1252 (utf-8 fails on bytes 0x92/0x96/0x97)")
print("    duplicates: {} identical rows".format(d2_raw.duplicated().sum()))
print("    !! only {} UNIQUE bodies in {} rows - templated data, "
      "each body repeated ~{}x".format(
          d2_raw["Body"].nunique(), len(d2_raw),
          len(d2_raw) // max(d2_raw["Body"].nunique(), 1)))

print("\n" + D3_FILE)
print("    columns   : {}".format(list(d3_raw.columns)))
print("    dtypes    : {}".format(dict(d3_raw.dtypes.astype(str))))
print("    rows      : {}".format(len(d3_raw)))
print("    missing   : {}".format(dict(d3_raw.isna().sum())))
print("    labels    : {}".format(dict(d3_raw["label"].value_counts())))
print("    duplicates: {} repeated texts".format(d3_raw["text"].duplicated().sum()))
print("    note      : 'Unnamed: 0' is a leftover index and 'label_num' mirrors "
      "'label'; neither exists in the master, so both are dropped")


# ---------------------------------------------------------------------------
# STEP 3 + 4 - map each dataset ONTO the master schema and normalise labels
# ---------------------------------------------------------------------------
rule("STEP 3 & 4 - MAPPING TO MASTER SCHEMA AND NORMALISING LABELS")


def to_master_schema(text_series, label_series, label_map, source):
    """Build a frame with the MASTER's exact column names and column order."""
    frame = pd.DataFrame({
        TEXT_COL: text_series.values,
        LABEL_COL: pd.Series(label_series.values).map(label_map).values,
    })
    frame = frame[MASTER_COLUMNS]          # enforce the master's column ORDER
    frame["__source"] = source             # bookkeeping only; dropped before save
    return frame


master = master_raw.copy()
master["__source"] = MASTER_FILE
print("{:24} -> already the master schema, untouched".format(MASTER_FILE))

# Body -> Message. Subject is DROPPED: the master has no subject column and we
# must not invent one. (The subjects here are also shuffled against the bodies.)
d2 = to_master_schema(d2_raw["Body"], d2_raw["Spam Label"],
                      {1: SPAM_LABEL, 0: HAM_LABEL}, D2_FILE)
print("{:24} -> 'Body' becomes '{}', 'Spam Label' becomes '{}' "
      "(1->{!r}, 0->{!r}); 'Subject' dropped".format(
          D2_FILE, TEXT_COL, LABEL_COL, SPAM_LABEL, HAM_LABEL))

# text -> Message, label -> Category. label already holds the words ham/spam,
# but it is mapped explicitly rather than trusted.
d3 = to_master_schema(d3_raw["text"], d3_raw["label"],
                      {"spam": SPAM_LABEL, "ham": HAM_LABEL}, D3_FILE)
print("{:24} -> 'text' becomes '{}', 'label' becomes '{}' "
      "('spam'->{!r}, 'ham'->{!r}); 'Unnamed: 0' and 'label_num' dropped".format(
          D3_FILE, TEXT_COL, LABEL_COL, SPAM_LABEL, HAM_LABEL))


# ---------------------------------------------------------------------------
# STEP 5 - clean, and drop invalid records
# ---------------------------------------------------------------------------
rule("STEP 5 - CLEANING")

before_counts = {}
for name, frame in ((MASTER_FILE, master), (D2_FILE, d2), (D3_FILE, d3)):
    spam = int((frame[LABEL_COL] == SPAM_LABEL).sum())
    ham = int((frame[LABEL_COL] == HAM_LABEL).sum())
    before_counts[name] = (len(frame), spam, ham)

invalid_total = 0
cleaned = []
for name, frame in ((MASTER_FILE, master), (D2_FILE, d2), (D3_FILE, d3)):
    n_before = len(frame)
    frame = frame.copy()
    frame[TEXT_COL] = frame[TEXT_COL].map(clean_text)

    bad_label = ~frame[LABEL_COL].isin(VALID_LABELS)     # e.g. the stray JSON row
    empty_text = frame[TEXT_COL].str.len() == 0          # missing / blank message
    dropped = frame[bad_label | empty_text]
    frame = frame[~(bad_label | empty_text)]

    invalid_total += len(dropped)
    print("{:24} {:>6} -> {:>6}   invalid removed: {}  "
          "(bad label {}, empty message {})".format(
              name, n_before, len(frame), len(dropped),
              int(bad_label.sum()), int(empty_text.sum())))
    for text, label in zip(dropped[TEXT_COL].head(3), dropped[LABEL_COL].head(3)):
        print("    dropped -> {}={!r}  {}={!r}".format(
            LABEL_COL, label, TEXT_COL, text[:60]))
    cleaned.append(frame)

master, d2, d3 = cleaned


# ---------------------------------------------------------------------------
# STEP 7 + 8 - duplicates (within AND across datasets) and label conflicts
# ---------------------------------------------------------------------------
rule("STEP 7 & 8 - DUPLICATES AND LABEL CONFLICTS")

# Priority order: the master is concatenated first, so when the same email
# exists in more than one file, the MASTER's copy and label are the ones kept.
pool = pd.concat([master, d2, d3], ignore_index=True)
pool["__key"] = pool[TEXT_COL].map(dedup_key)

# --- label conflicts: one email text carrying both labels -------------------
per_key_labels = pool.groupby("__key")[LABEL_COL].nunique()
conflict_keys = set(per_key_labels[per_key_labels > 1].index)
print("Emails appearing with BOTH labels: {}".format(len(conflict_keys)))

if conflict_keys:
    print("\nConflicts found (resolution: master's label wins, else majority):")
    for key in list(conflict_keys)[:10]:
        rows = pool[pool["__key"] == key]
        sources = ", ".join("{}={}".format(s, l)
                            for s, l in zip(rows["__source"], rows[LABEL_COL]))
        print("    {!r}".format(rows[TEXT_COL].iloc[0][:60]))
        print("        {}".format(sources))
        in_master = rows[rows["__source"] == MASTER_FILE]
        winner = (in_master[LABEL_COL].iloc[0] if len(in_master)
                  else rows[LABEL_COL].mode().iloc[0])
        print("        -> resolved to {!r} ({})".format(
            winner, "from master" if len(in_master) else "majority vote"))
    if len(conflict_keys) > 10:
        print("    ... and {} more".format(len(conflict_keys) - 10))

    # Apply the resolution to every copy before de-duplicating.
    resolved = {}
    for key, group in pool[pool["__key"].isin(conflict_keys)].groupby("__key"):
        in_master = group[group["__source"] == MASTER_FILE]
        resolved[key] = (in_master[LABEL_COL].iloc[0] if len(in_master)
                         else group[LABEL_COL].mode().iloc[0])
    mask = pool["__key"].isin(conflict_keys)
    pool.loc[mask, LABEL_COL] = pool.loc[mask, "__key"].map(resolved)

# --- de-duplicate: keep the FIRST copy, i.e. the master's -------------------
n_before_dedup = len(pool)
unique_pool = pool.drop_duplicates(subset="__key", keep="first").copy()
duplicates_removed = n_before_dedup - len(unique_pool)

print("\nRows pooled                : {}".format(n_before_dedup))
print("Duplicate emails removed   : {}  (exact match after lowercase + "
      "whitespace normalisation)".format(duplicates_removed))
print("Unique emails remaining    : {}".format(len(unique_pool)))
print("\nUnique emails contributed by each file (master takes precedence):")
for name in (MASTER_FILE, D2_FILE, D3_FILE):
    part = unique_pool[unique_pool["__source"] == name]
    print("    {:24} {:>5}   spam {:>4}   ham {:>4}".format(
        name, len(part),
        int((part[LABEL_COL] == SPAM_LABEL).sum()),
        int((part[LABEL_COL] == HAM_LABEL).sum())))


# ---------------------------------------------------------------------------
# STEP 6 + 9 - keep the whole master, then top it up in a balanced way
# ---------------------------------------------------------------------------
rule("STEP 6 & 9 - SAMPLING STRATEGY")

base = unique_pool[unique_pool["__source"] == MASTER_FILE]
extra = unique_pool[unique_pool["__source"] != MASTER_FILE]

base_spam = int((base[LABEL_COL] == SPAM_LABEL).sum())
base_ham = int((base[LABEL_COL] == HAM_LABEL).sum())
extra_spam_pool = extra[extra[LABEL_COL] == SPAM_LABEL]
extra_ham_pool = extra[extra[LABEL_COL] == HAM_LABEL]

print("Master keeps ALL its valid, unique rows : {}  (spam {}, ham {} -> {:.1%} spam)"
      .format(len(base), base_spam, base_ham, base_spam / len(base)))
print("Additional unique spam available       : {}".format(len(extra_spam_pool)))
print("Additional unique ham  available       : {}".format(len(extra_ham_pool)))

# Take EVERY available extra spam: spam is the minority class and raising it is
# the whole point of the merge.
add_spam = extra_spam_pool

# Take an EQUAL number of extra ham. This matters: the added emails are long
# "Subject: ..." messages while the master is short SMS text. Adding only spam
# in that style would let the model learn "long email = spam" instead of
# learning spam itself. Matching the counts keeps the new material
# style-balanced, and it satisfies the rule that ham must grow too.
n_add_ham = min(len(add_spam), len(extra_ham_pool))
add_ham = extra_ham_pool.sample(n=n_add_ham, random_state=RANDOM_STATE)

print("\nStrategy")
print("  1. keep 100% of the master           -> {} rows".format(len(base)))
print("  2. add every extra spam found        -> +{} spam".format(len(add_spam)))
print("  3. add the same number of extra ham  -> +{} ham (sampled, random_state={})"
      .format(len(add_ham), RANDOM_STATE))
print("  4. leave {} surplus ham unused - adding it would only make the class "
      "balance worse".format(len(extra_ham_pool) - len(add_ham)))
print("\nWhy not 50/50: only {} extra unique spam emails exist in total, and the"
      "\nmaster's {} ham rows must all be kept, so a 50/50 split is not reachable"
      "\nwithout discarding the master. This maximises spam instead.".format(
          len(extra_spam_pool), base_ham))


# ---------------------------------------------------------------------------
# STEP 10 + 12 - merge and shuffle
# ---------------------------------------------------------------------------
rule("STEP 10 & 12 - MERGE AND SHUFFLE")

final = pd.concat([base, add_spam, add_ham], ignore_index=True)
final = final.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
print("Merged {} rows and shuffled with random_state={}".format(len(final), RANDOM_STATE))

source_breakdown = final["__source"].value_counts()

# Drop the bookkeeping columns -> back to EXACTLY the master's columns.
final = final[MASTER_COLUMNS]


# ---------------------------------------------------------------------------
# STEP 14 - verify the schema before writing anything
# ---------------------------------------------------------------------------
rule("STEP 14 - SCHEMA VERIFICATION AGAINST " + MASTER_FILE)

n_empty = int((final[TEXT_COL].str.strip().str.len() == 0).sum())
n_dupes = int(final[TEXT_COL].map(dedup_key).duplicated().sum())

checks = [
    ("column names identical",
     list(final.columns) == MASTER_COLUMNS,
     "{} == {}".format(list(final.columns), MASTER_COLUMNS)),
    ("column order identical",
     all(a == b for a, b in zip(final.columns, MASTER_COLUMNS)),
     " , ".join(final.columns)),
    ("column count identical",
     len(final.columns) == len(MASTER_COLUMNS),
     "{} == {}".format(len(final.columns), len(MASTER_COLUMNS))),
    ("dtypes compatible",
     all(final[c].dtype == master_raw[c].dtype for c in MASTER_COLUMNS),
     dict(final.dtypes.astype(str))),
    ("label vocabulary matches master",
     set(final[LABEL_COL].unique()) <= set(VALID_LABELS),
     sorted(final[LABEL_COL].unique())),
    ("no extra columns introduced",
     not [c for c in final.columns if c not in MASTER_COLUMNS],
     "none"),
    ("no empty messages", n_empty == 0, "{} empty".format(n_empty)),
    ("no duplicate messages", n_dupes == 0, "{} duplicates".format(n_dupes)),
    ("no missing values",
     int(final.isna().sum().sum()) == 0,
     dict(final.isna().sum())),
]

all_passed = True
for name, passed, detail in checks:
    print("  [{}] {:34} {}".format("PASS" if passed else "FAIL", name, detail))
    all_passed &= bool(passed)

if not all_passed:
    sys.exit("\nSchema verification FAILED - nothing was written.")


# ---------------------------------------------------------------------------
# STEP 18 - save
# ---------------------------------------------------------------------------
final.to_csv(OUT_FILE, index=False, encoding="utf-8")
print("\nAll checks passed -> wrote {}".format(OUT_FILE))


# ---------------------------------------------------------------------------
# STEP 13 - the before / after report
# ---------------------------------------------------------------------------
rule("STEP 13 - BEFORE / AFTER REPORT")

print("BEFORE MERGING (as loaded, after schema mapping)\n")
print("  {:<26}{:>8}{:>8}{:>8}".format("Dataset", "Total", "Spam", "Ham"))
print("  " + "-" * 50)
for name, (total, spam, ham) in before_counts.items():
    print("  {:<26}{:>8}{:>8}{:>8}".format(name, total, spam, ham))
totals = [sum(v[i] for v in before_counts.values()) for i in range(3)]
print("  " + "-" * 50)
print("  {:<26}{:>8}{:>8}{:>8}".format("combined", totals[0], totals[1], totals[2]))

final_spam = int((final[LABEL_COL] == SPAM_LABEL).sum())
final_ham = int((final[LABEL_COL] == HAM_LABEL).sum())

print("\n\nAFTER MERGING\n")
print("  {:<26}{:>8}".format("Total emails", len(final)))
print("  {:<26}{:>8}".format("Spam emails", final_spam))
print("  {:<26}{:>8}".format("Ham emails", final_ham))
print("  {:<26}{:>7.2f}%".format("Spam percentage", final_spam / len(final) * 100))
print("  {:<26}{:>7.2f}%".format("Ham percentage", final_ham / len(final) * 100))
print("  {:<26}{:>8}".format("Duplicates removed", duplicates_removed))
print("  {:<26}{:>8}".format("Invalid records", invalid_total))
print("  {:<26}{:>8}".format("Label conflicts", len(conflict_keys)))

print("\n\nRECORDS CONTRIBUTED BY EACH DATASET\n")
print("  {:<26}{:>8}{:>9}".format("Dataset", "Rows", "Share"))
print("  " + "-" * 43)
for name in (MASTER_FILE, D2_FILE, D3_FILE):
    n = int(source_breakdown.get(name, 0))
    print("  {:<26}{:>8}{:>7.1f}%".format(name, n, n / len(final) * 100))

master_share = before_counts[MASTER_FILE][1] / before_counts[MASTER_FILE][0]
print("\n\nCLASS BALANCE: master was {:.1%} spam -> final is {:.1%} spam".format(
    master_share, final_spam / len(final)))
print("Saved: {}  ({} rows, columns {})".format(
    OUT_FILE, len(final), list(final.columns)))
