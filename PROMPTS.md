# Prompt and filter index

The templates below are embedded in executable Python so that the formatting, fields and parsing rules can be read together. Search the linked modules for the named functions or constants.

| Stage | Implementation |
| --- | --- |
| HaluReal subject selection | [63-subject map and quotas](pipeline/real/scripts_zh/select_seeds_subject.py) |
| HaluReal question and answer generation | [WikiQAZH](pipeline/real/utils/generate_question_zh.py) and [English templates](pipeline/real/scripts_en/generate_subject_qa_en.py) |
| HaluReal local checks | [reference cleaning](pipeline/real/utils/ref_cleaner.py) and [question gates](pipeline/real/utils/query_gates.py) |
| HaluReal model checks | [split QC](pipeline/real/scripts_zh/query_qc_split.py), [consensus](pipeline/real/scripts_zh/judge_low_score_semantic_consensus.py) and [subject verification](pipeline/real/scripts_zh/validate_filtered_subjects_glm52.py) |
| HaluReal grading | [_IS_HALLUCINATION_PROMPT_ZH and _EN](pipeline/real/tasks_zh/precise_qa_zh.py) and [three-pass aggregation](pipeline/real/scripts_zh/repeat_judge_stability.py) |
| HaluFake procedural construction | [seed generators](pipeline/fake/tasks_zh/entities_generation_zh.py) |
| HaluFake question writing | [entities](pipeline/fake/tasks_zh/nonsense_questioner_zh.py), [premise changes](pipeline/fake/tasks_zh/premise_questioner.py) and [HalluQA adaptations](pipeline/fake/tasks_zh/halluqa_questioner_zh.py) |
| HaluFake automated filters | [candidate filters](pipeline/fake/scripts_zh/build_unified_schema.py), [existence checks](pipeline/fake/tasks_zh/web_existence_check.py) and [difficulty](pipeline/fake/scripts_zh/difficulty_filter.py) |
| HaluFake rubric and grading | [_RUBRIC_SYS, _rubric_user, _JUDGE_SYS and _judge_user](pipeline/fake/tasks_zh/rubric_judge_zh.py) |
| HaluFake translation | [SYSTEM_PROMPT and balanced sampling](pipeline/fake/scripts_zh/translate_entry_10pct_en.py) |

When evaluating the tested model, send only the question. The grading prompts receive additional evidence or reference truth. Their fields are not model inputs.
