# Dataset fields

All exported files in `data/` are UTF-8 JSON Lines. Read one object per line. IDs retain the source row number with a task prefix. Gaps within a split are expected. Use the file path together with the ID when joining English translations and their originals.

| Field | Meaning |
| --- | --- |
| id, language | Stable task ID and question language |
| prompt, label | Question shown to the model and reference answer or corrective truth |
| title, article_url, page_id, categories | HaluReal article and its Wikipedia metadata |
| reference | Frozen evidence excerpt. Live article text can change. |
| domain, subject, region | Topic labels and geographic scope. Region describes the subject matter of a question. |
| popularity, difficulty | Source popularity from 0 to 9 and its coarse bin. The five-model selection scores are kept separately. |
| method, method_name, family, subtype | HaluFake ID from M1 to M23 and its category labels |
| false_premise | Specific claim to check |
| rubric.criteria, rubric.anchors | Item-level grading instructions and available 1–5 anchors. Keys are strings. The original fake-0250 record lacks an explicit score-2 anchor. |
| source | HaluFake generation and verification metadata |

The Chinese HaluFake split covers 289 fabricated entities (M1–M6), 535 misplaced facts (M7–M17) and 153 belief or premise traps (M18–M23). An absence of search results alone does not establish that a claim is false.

## Selection records

In `construction/`, the order of each ratings array follows `models.json`. HaluReal has three scores per model and HaluFake has one. The nested `record` contains the retained metadata. A missing record indicates that the item did not reach the export. These files include rejected items and evaluation labels. Use only the files in `data/` for the benchmark.

- In real_zh and real_en, consensus_removed is true for a removal, false for a checked retention, null when not run, and "unresolved" when the check failed. human_qc has three ordered booleans for question-answer correspondence, evidence support and subject validity. A null value means the item did not reach human review.
- fake_candidates captures the drafts. fake_existence records cached checks by candidate index. fake_quota maps the 1,500 selected rows to the draft indices. fake_graded contains the 1,456 rows with generated rubrics. fake_translations contains the archived translation outputs.
- The 109 paired HaluFake translations have identical IDs across languages. Only the 977 rows in data/zh/fake.jsonl enter the Chinese evaluation.

## Minimal reader

```python
from pathlib import Path
import json

def read_split(task, language="zh"):
    with (Path("data") / language / (task + ".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

print(next(read_split("real"))["prompt"])
assert sum(1 for _ in read_split("fake")) == 977
```
