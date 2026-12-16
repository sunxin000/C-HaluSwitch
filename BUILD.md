# Constructing C-HaluSwitch

## Reproduce the release

At the repository root, run the following checks. The first uses the standard library only. The second also needs the pipeline dependencies. It runs in a temporary directory.

```bash
python -B reproduce.py
python -m pip install -r requirements.txt
python -B replay_quota.py
```

The first script starts from archived post-QC HaluReal questions and HaluFake candidate, quota and rubric records. It recomputes difficulty selection, reapplies the consensus and human decisions, selects the translated items, and verifies the five JSONL exports. The second executes the HaluFake candidate filters, quotas and method remapping and checks all 1,500 selected candidate IDs, labels and positions. Original human decisions are included as three booleans per question. Annotation staff, comments and service metadata are excluded.

## HaluReal

| Stage | Chinese | English |
| --- | ---: | ---: |
| Source articles | 355,571 | 44,754 |
| Selected seeds | 200,000 | 40,749 |
| Question checks passed | 5,113 | 920 |
| Difficulty selection | 4,271 | 761 |
| Semantic consensus check | 4,180 | 750 |
| Human screening | 3,999 | 712 |

The Chinese input is derived from a July 2026 Wikipedia snapshot. The earliest preserved Chinese question table has 5,113 rows. The earlier 5,243 drafts and the individual records for the 130 exclusions cannot be recovered from that checkpoint. The source dump transformation into the original popularity and region tables is upstream of the included pipeline. Historical names containing 5500 refer to a generation target.

For a new run, supply an article table with the fields listed in [external_inputs.json](construction/external_inputs.json). Obtain [Wikipedia dumps](https://dumps.wikimedia.org/) and prepare the source metadata, including popularity bins, before subject sampling. The source checksums identify the inputs used in the experiments. A newer snapshot will produce different articles. The released questions include the exact passages used for evaluation.

Work in a clean copy of the repository. The pipeline writes derived files in its own data and output folders. Set OPENAI_BASE_URL, OPENAI_API_KEY if needed, and model aliases before making calls. The adapter uses GLM-5.2 as the default unless DEFAULT_MODEL is set. Set provider-specific thinking options explicitly. The pipeline can optionally use a Transformers tokenizer through Q_GENERATOR_TOKENIZER. It falls back to character counts if the tokenizer is unavailable.

```bash
cd pipeline/real
mkdir -p data/zh_wiki data/wiki_data logs
# If the source is in traditional Chinese, use scripts_zh/simplify_wiki_source.py first.
python scripts_zh/select_seeds_subject.py --target 200000 \
  --input data/zh_wiki/doc_zhwiki_official_h_score.sc.jsonl \
  --output data/zh_wiki/seeds_200000.jsonl
python scripts_en/select_seeds_en.py --target 50000
export ALLOW_REMOTE=1
bash run_pipeline.sh generate
bash run_pipeline.sh split-qc
bash run_pipeline.sh five-model-eval
bash run_pipeline.sh simplicity
bash run_pipeline.sh knowledge-filter
bash run_pipeline.sh subject-validation
```

The combined runner expects both languages. For Chinese only, use the zh commands in [run_pipeline.sh](pipeline/real/run_pipeline.sh) and pass `--lang zh` for subject validation. The Chinese sampling stage draws from 63 subjects and balances geography and source popularity. It generates a question and a short answer, then checks textual support, ambiguity, subjectivity, temporal stability and sensitivity. Generation and judging require an accessible model server.

The five models are listed in [models.json](construction/models.json). For each question, use the smallest of the five three-pass mean grades to assign a tier. Within tiers 5 and 4, rank the rows by the SHA-256 digest of `20260807|index|prompt`. Remove 60% and 40% respectively. The consensus step checks low-scoring questions for matching responses without using the gold answer.

For new candidates, have people verify that the answer addresses the question, is supported by the excerpt and has the correct subject. Supply a UTF-8 CSV with the question in `prompt` and one 是 or 否 per column named in QC_COLUMNS in [apply_human_qc.py](pipeline/real/scripts_zh/apply_human_qc.py). Exclude an item on any negative decision. The legacy finalize command checks the historical counts. Use fresh decisions and adjust those count checks for a newly generated pool. Do not apply saved human decisions to new questions.

## HaluFake

| Stage | Items |
| --- | ---: |
| Draft candidates | 2,188 |
| Deduplication and quotas | 1,500 |
| Successful rubric generation | 1,456 |
| Five-model filtering | 1,086 |
| Chinese evaluation subset | 977 |
| English translations | 109 |

The premise seed tables and geographic seeds are under [pipeline/fake/data](pipeline/fake/data/zh_refusal). A fresh generation run also uses historical people and species tables. Put the CSVs under data/zh_refusal/person and data/zh_refusal/species, using the names and schemas in the external input manifest. The species distribution file stores provinces separated by a vertical bar or the Chinese enumeration comma. For historical names, see [download_zh_seeds.py](pipeline/fake/scripts_zh/download_zh_seeds.py) and [extract_cbdb_assocs.py](pipeline/fake/scripts_zh/extract_cbdb_assocs.py). Use [build_species_zh_names.py](pipeline/fake/scripts_zh/build_species_zh_names.py) for the Chinese names in the Catalogue of Life China database. The [expansion script](pipeline/fake/scripts_zh/expand_seeds_from_corpus.py) can extend premise tables if separate encyclopedia inputs are available.

```bash
cd pipeline/fake
mkdir -p data/zh_refusal/save data/zh_refusal/ext_sources
python scripts_zh/build_unified_schema.py generate
```

Check the entities in `data/zh_refusal/save/_fab_entities.jsonl` against relevant sources. A search helper is available in [web_existence_check.py](pipeline/fake/tasks_zh/web_existence_check.py). Record each resolved decision as a JSON object with integer `idx` and boolean `exists` in `data/zh_refusal/ext_sources/existence_cache.jsonl`. Review inconclusive matches before proceeding. Only use the cached decisions in this release with the exact archived candidates.

```bash
python scripts_zh/build_unified_schema.py finalize
python scripts_zh/relabel_methods_m123.py
python scripts_zh/finalize_rubric.py
python scripts_zh/qc_unified_schema.py
bash scripts_zh/select_items.sh
python scripts_zh/translate_entry_10pct_en.py
```

The candidate filter checks truth fields, boilerplate, collisions with real entities, similar questions and repeated false premises. Quotas are applied using the original method names before remapping to M1–M23. The public adapter accepts both historical and remapped labels. Rubric generation makes up to six attempts per item. Five single-pass grades determine the minimum score. A seeded shuffle (0) removes 60% of tier 5 and 40% of tier 4. The translation sampler uses seed 20260811 with balanced quotas over the 23 methods.

## Scope

The [prompt index](PROMPTS.md) links each step to the implementation. The offline checks reproduce the frozen release. Fresh model generation, translation, web results and human judgments can vary. Raw encyclopedia collections, third-party databases, internal deployment clients, annotation system exports and private model logs are outside this distribution.
