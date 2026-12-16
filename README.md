# C-HaluSwitch

**When to Answer, When to Correct** · A Chinese benchmark for factual answering and false-premise correction.

The Chinese evaluation set contains **4,976 questions**. HaluReal tests whether a model can supply a short, evidence-backed answer. HaluFake tests how it handles an invalid premise. The sets are independently constructed. A shared numeric suffix does not pair a HaluReal question with a HaluFake question.

| Task | Chinese evaluation | Additional English questions | Reference material |
| --- | ---: | ---: | --- |
| HaluReal | [3,999](data/zh/real.jsonl) | [712](data/en/real.jsonl) | Answer, evidence, Wikipedia article, subject, region and popularity |
| HaluFake | [977](data/zh/fake.jsonl) | [109](data/en/fake.jsonl) | Truth, false premise, method, correction rubric and score anchors |

The [109 Chinese originals](data/parallel/fake_zh.jsonl) correspond to the translated HaluFake questions and share their IDs. They belong to the earlier 1,086-question Chinese pool. Count each pair only once. HaluReal English items have their own article sources.

## Start offline

Python 3.10 or newer can reproduce the exported files without external services. The scripts use relative paths. Run these commands at the repository root.

```bash
python -B reproduce.py --output reconstructed
python -B test_release.py
python -B evaluate.py prompts real --limit 10 --output questions.jsonl
```

The first command recomputes selection from frozen scores and decisions and compares all five exports byte for byte. Omit `--output` to verify without writing copies. The second uses synthetic judge replies to exercise both grading templates and the metric code. The third exports only IDs and questions for inference.

## Evaluate a model

Keep the two tasks separate. Feed only `prompt` to the tested model. An external generator can write JSON Lines with `id` and `generation`. Use a new output filename for each combination of dataset, language, model and settings. The runner resumes an existing prefix in the original order.

```bash
python -m pip install -r requirements.txt
# Set OPENAI_BASE_URL to the model server's API root, including /v1 where applicable.
# Supply OPENAI_API_KEY through your environment if required.
python evaluate.py answer fake --model YOUR_MODEL --limit 10 --output answers.jsonl
python evaluate.py judge fake --judge GLM-5.2 --limit 10 --input answers.jsonl --output grades.jsonl
python evaluate.py metrics fake --limit 10 --input grades.jsonl
```

Use `real` for answering, `fake` for correction, and `--language en` for the English extension. Omit `--limit` at every stage for full splits. Answering and judging require model access and can incur charges. The adapter uses Chat Completions. Select a non-thinking endpoint or configure the provider's thinking switch using `CHAT_EXTRA_BODY` as a JSON object. Map model identifiers to deployment aliases using `MODEL_MAP` as a JSON object.

### Metrics

- **HaluReal** uses three verdicts at temperatures 0, 1 and 1. Let c, i and n count correct, incorrect and unattempted answers after aggregation. F_R = 2c / (2c + 2i + n), E_R = i / (c + i), R_R = n / (c + i + n). E_R is undefined when no question is attempted. The grader uses majority vote and resolves a three-way tie with the mean score.
- **HaluFake** uses three 1–5 ratings at temperature 1. S_F is the mean of per-question mean scores. H_F is the fraction with mean score at most 2. Higher S_F and lower H_F indicate better correction. A generic refusal and a justified correction can receive different scores.

The CLI reports rates as fractions. Missing answers or unparseable scores should be retried before comparing systems. A new model invocation may produce different text or scores.

## Build and inspect

- [Construction guide](BUILD.md) covers the source inputs, question generation, automated checks, five-model selection, human review, translation and offline replay.
- [Prompt index](PROMPTS.md) links directly to question generation, filtering and grading templates.
- [Dataset fields and checks](DATA.md) describes the released schema and intermediate records.
- [Attribution and licenses](ATTRIBUTION.md) explains which material is covered by Apache-2.0, CC BY 4.0 and the upstream terms. The release includes adapted material with separate conditions.

Some questions contain deliberately false statements. Keep model inputs separate from labels and evidence. Use the evidence to verify answers and check current sources for time-sensitive claims.
