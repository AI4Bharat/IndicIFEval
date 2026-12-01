# Lm Eval Harness

In your python environment 
- Install lm eval harness from https://github.com/EleutherAI/lm-evaluation-harness


## Installation setup
```bash
# Create a new Conda environment with Python 3.10
conda create -n lmeval python=3.10
conda activate lmeval

# Clone the repository
git clone https://github.com/EleutherAI/lm-evaluation-harness

pip install -r requirements.txt

# Change directory
cd lm-evaluation-harness/

# Install the package in editable mode
pip install -e .
pip install -e .[vllm]
```

## Usage
```bash
model="path/to/model"
task_string="indicifeval_ground_xx,indicifeval_trans_xx" # Replace xx with language(s)
OUTPUT_PATH="results/$model/"

echo "########Evaluating model $model#########"
lm_eval --model vllm \
    --model_args "pretrained=$model,max_model_len=8192,dtype=auto,gpu_memory_utilization=0.8,trust_remote_code=True,enable_thinking=True" \ # or enable_thinking=False
    --include_path "path/to/custom_configs/" \
    --gen_kwargs "temperature=0,max_gen_toks=4096" \
    --tasks $task_string \
    --batch_size auto \
    --output_path $OUTPUT_PATH \
    --log_samples \
    --num_fewshot 0 \
    --apply_chat_template \
    --confirm_run_unsafe_code
```

## Romanized splits

Every Indic language also has a romanized split (`<lang>_roman`, the prompt transliterated into Latin script; see the
dataset card). Their tasks are `indicifeval_ground_<lang>_roman` and `indicifeval_trans_<lang>_roman`, e.g.

```bash
task_string="indicifeval_ground_hi_roman,indicifeval_trans_hi_roman"
```

The checkers (`custom_configs/*/instructions/<lang>_roman_instructions.py`, built by `roman_checkers.py`) are the
native-language checkers with Latin-script rules:

- Romanized spelling is not standardized, so text matches (keywords, keyword frequency, forbidden words, first word,
  end phrase, postscript and section markers, constrained-response options) compare the response and the expected
  text after lowercasing, removing Latin diacritics and collapsing doubled vowels (aa -> a, ee/ii -> i, oo/uu -> u).
- Words and sentences are counted with the English rules; a danda in a romanized answer ends a sentence.
- Constrained-response options are the canonical romanized options that every `<lang>_roman` prompt quotes.
- Letter-frequency instructions use the first Latin letter of the native letter's romanization (e.g. क -> `k`).
- Rows that ask for an answer in a native script keep their native-script kwargs and native checks.

Tests: `pytest tests/test_roman_checkers.py` (set `INDICIFEVAL_DATA_DIR` to a local copy of the dataset to also check
every romanized row).
