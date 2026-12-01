# Post-training benchmark sources

The wheel includes static UTF-8 JSON Lines files compressed with gzip. The
catalog reports each source revision. Dataset reads and scoring require local
files only.

| Packaged split | Pinned source | Source SHA-256 |
| --- | --- | --- |
| `ifeval` | [Google Research test prompts](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/data/input_data.jsonl) | `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49` |
| `gsm8k` | [OpenAI test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| `mmlu-pro` | [TIGER-Lab test split](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet) | `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8` |
| `mmlu-pro-validation` | [TIGER-Lab validation examples](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/validation-00000-of-00001.parquet) | `139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078` |
| `math-500` | [Hugging Face's copy of the PRM800K MATH test subset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl) | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| `mmmlu-zh-cn` | [OpenAI Simplified Chinese test split](https://huggingface.co/datasets/openai/MMMLU/blob/325a01dc3e173cac1578df94120499aaca2e2504/test/mmlu_ZH-CN.csv) | `cb4354776463e0414597a4685588d72eb5cb6a1d79caf3efa0c9e0c2764786f1` |
| `medmcqa` | [Open Life Science AI labeled validation split](https://huggingface.co/datasets/openlifescienceai/medmcqa/blob/91c6572c454088bf71b679ad90aa8dffcd0d5868/data/validation-00000-of-00001.parquet) | `b768a1ea34afc9f80d3106d9b21f80fa8a00ec450a1f6cd641af72ca9e591021` |
| `mgsm` | [Google Research evaluation TSVs](https://github.com/google-research/url-nlp/tree/452a21ad3dae5668c06ceeac21ff073e1e40f9be/mgsm) | `1ac61debb4df9d89ee26bbfe18b12bbede1d254e3924daeca9ef205fde3c085c` |

IFEval, GSM8K and MATH-500 preserve the source JSONL bytes. For MMLU-Pro, read
each source Parquet table in order with PyArrow and serialize each row with
`json.dumps(row, ensure_ascii=False, separators=(",", ":"))` and a trailing LF.
For MMMLU and MedMCQA, read the CSV and Parquet rows in source order. Store
`id`, `question`, `choices`, `answer` and `subject` in the same JSONL format.
Form MMMLU IDs from the subject and the CSV's first (unnamed) column. Use
MedMCQA's existing IDs and convert its zero-based `cop` labels to A–D.
The MGSM checksum covers the original `mgsm_*.tsv` files concatenated in
filename order. Read each file in that order as tab-delimited question and
answer pairs. Store `id`, `question`, `answer` and `language`, with IDs
formed from the language code and zero-based row number. Remove grouping
commas from MGSM answer keys. All gzip headers use an empty filename and
`mtime=0`.

- **IFEval** uses 25 published instruction checkers and Google's strict and
  loose response variants. The checkers and registry come from the data
  revision above with unused instructions and generation-only registry entries
  omitted. The character-frequency checker follows the published parameters
  for punctuation, and language detection uses a fixed seed. Sentence segmentation uses
  [the English Punkt parameters](https://github.com/nltk/nltk_data/blob/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip)
  (archive SHA-256 `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`),
  with trailing newlines normalized.
  The headline accuracy is prompt-level strict accuracy. Overall
  instruction-level accuracy weights each prompt by its instruction count.
- **GSM8K** requests the final `#### <number>` delimiter and uses
  [OpenAI's answer extraction and exact comparison](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py).
- **MMLU-Pro** uses five subject-matched validation examples and the
  answer extraction sequence from
  [TIGER's API evaluation script](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/f418b116db00b065c2aea046518d8fcf74d39872/evaluate_from_api.py).
  The [dataset card](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/README.md)
  lists the dataset under MIT.
- **MATH-500** requests a final boxed expression. GPUStack first compares
  [PRM800K's normalized strings](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/grading/math_normalize.py)
  and uses [Math-Verify](https://github.com/huggingface/Math-Verify) for bounded
  symbolic comparison of nonidentical expressions.
- **MMMLU (Simplified Chinese)** uses the complete ZH-CN test split. OpenAI's
  [dataset card](https://huggingface.co/datasets/openai/MMMLU/blob/325a01dc3e173cac1578df94120499aaca2e2504/README.md)
  lists MIT and credits Hendrycks et al., [Measuring Massive Multitask
  Language Understanding](https://arxiv.org/abs/2009.03300). GPUStack asks for
  a final choice in Chinese and compares the selected letter with the
  published answer. The assets include the OpenAI and original MMLU MIT
  notices.
- **MedMCQA** uses the public labeled validation split to score the final
  option letter against the published `cop` key. The pinned
  [dataset card](https://huggingface.co/datasets/openlifescienceai/medmcqa/blob/91c6572c454088bf71b679ad90aa8dffcd0d5868/README.md)
  declares Apache-2.0. The assets include that license and the original
  [MedMCQA repository's MIT notice](https://github.com/medmcqa/medmcqa/blob/c59ef14ca1990266c4107c7864b45a20fd93e5e0/LICENSE.md).
  Cite Pal, Umapathi and Sankarasubbu, [MedMCQA](https://proceedings.mlr.press/v174/pal22a.html).
- **MGSM** includes all ten translated test files and the English reference
  split, with 250 questions per language. GPUStack uses zero-shot prompts in
  each language and compares the integer on the final labeled line with
  the source answer key. The [source license](https://github.com/google-research/url-nlp/blob/452a21ad3dae5668c06ceeac21ff073e1e40f9be/mgsm/LICENSE)
  is CC BY 4.0. Cite Shi et al., [Language Models are Multilingual
  Chain-of-Thought Reasoners](https://arxiv.org/abs/2210.03057). The assets
  also include the GSM8K MIT notice for the original questions.
