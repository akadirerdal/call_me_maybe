*This project has been created as part of the 42 curriculum by aerdal.*

# Call Me Maybe — Introduction to Function Calling in LLMs

## Description

**Call Me Maybe** is a reliable function-calling engine built on top of a small language model (`Qwen/Qwen3-0.6B`). While small language models (~0.6B parameters) struggle to reliably produce valid JSON or adhere to strict parameter schemas via prompting alone (often failing ~70% of the time), this project achieves **100% syntactic and schema validity** by implementing **constrained decoding** at the token level.

Given:
1. A list of available function definitions (`data/input/functions_definition.json`) specifying function names, descriptions, parameter names/types, and return types.
2. A list of natural-language user requests (`data/input/function_calling_tests.json`).

The system translates each natural-language prompt into a structured JSON object containing the original `prompt`, the chosen function `name`, and a `parameters` dictionary whose keys and value types strictly conform to the function schema.

---

## Instructions

### Prerequisites
- Python **3.10** or later
- [`uv`](https://docs.astral.sh/uv/) package manager

### Installation
Install dependencies and set up the virtual environment using `uv`:
```bash
make install
# or directly:
uv sync
```

### Execution
Run the program with default paths (`data/input/functions_definition.json`, `data/input/function_calling_tests.json`, and `data/output/function_calls.json`):
```bash
make run
# or directly:
uv run python -m src
```

Specify custom paths via command-line arguments:
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

### Debugging, Linting, and Cleaning
```bash
make debug        # Run with Python's built-in pdb debugger
make lint         # Run flake8 and mypy with required flags
make lint-strict  # Run flake8 and mypy --strict
make test         # Execute the pytest unit test suite
make clean        # Remove caches (__pycache__, .mypy_cache, .pytest_cache) and output files
```

---

## Algorithm Explanation (Constrained Decoding)

Instead of asking the LLM to freely generate text and hoping the output parses as JSON, our `ConstrainedDecoder` guides token selection step by step using a deterministic character-level Finite State Machine (`FunctionCallConstraint`):

1. **Vocabulary Reverse Mapping (`src/vocabulary.py`)**:
   - The Qwen tokenizer uses byte-level BPE (GPT-2 style), where raw UTF-8 bytes (`0..255`) are mapped to printable Unicode characters (e.g., a leading space `0x20` becomes `Ġ`).
   - At startup, `Vocabulary` loads `vocab.json` (via `get_path_to_vocab_file()`) and inverts the byte-to-Unicode table so every token ID (`0..151642`) is decoded to its exact string contribution.
   - To accelerate token filtering, all vocabulary tokens are bucketed by their first character (`_first_char_index`).

2. **Schema-Driven Finite State Machine (`src/constraints.py`)**:
   - The FSM walks through ten phases in sequence:
     - `PREFIX`: Forces the fixed opening literal `'{"name": "'`.
     - `NAME`: Restricts generation to valid prefixes of function names defined in `functions_definition.json`. Once a function name is completed, the FSM locks onto that `FunctionDefinition` and loads its ordered parameter schema.
     - `AFTER_NAME`: Forces the literal `'", "parameters": {'`.
     - `PARAM_KEY`: Forces the exact parameter key literal `'"<param_name>": '` for the current parameter index.
     - `VALUE_NUMBER` / `VALUE_STRING` / `VALUE_BOOLEAN`: Constrains the parameter value according to its schema type:
       - `number` (float): Allows optional `-`, digits, and requires a decimal point `.` followed by at least one fractional digit before allowing the delimiter (`,` or `}`).
       - `integer`: Allows optional `-` and digits, forbidding decimal points.
       - `boolean`: Allows only characters forming `true` or `false`.
       - `string`: Requires an opening `"`, permits printable ASCII characters while tracking backslash escapes (`\"`, `\\`, `\n`, `\t`, etc.), and transitions on an unescaped closing `"`.
     - `SEPARATOR`: Forces `", "` between parameters and loops back to `PARAM_KEY`.
     - `SUFFIX`: Forces `"}}"` after the last parameter.
     - `DONE`: Halts generation immediately (no waiting for `<|endoftext|>`).

3. **Token-Level Logit Masking (`src/decoder.py`)**:
   - At each step, the FSM reports `allowed_next()` (the set of valid next characters).
   - Candidate tokens starting with any allowed character are tested against `constraint.accepts(token_text)`, which snapshots the FSM, simulates advancing through every character in the multi-character token, and restores the snapshot.
   - The model is queried via `get_logits_from_input_ids(input_ids)`. All illegal tokens have their logits set to $-\infty$, and `np.argmax` selects the highest-probability legal token.

---

## Design Decisions

- **Character-Level FSM with Multi-Character Token Simulation**: Tokenizers often merge structural characters with content (e.g., `": "`, `2.0`, `}}`). Rather than restricting the LLM to single-character tokens, `accepts()` simulates multi-character tokens across state transitions, preserving the LLM's natural tokenization and speed.
- **Strict Pydantic Validation (`src/models.py`, `src/io_utils.py`)**: Every input and output structure (`ParameterSpec`, `FunctionDefinition`, `TestPrompt`, `FunctionCall`) is validated with Pydantic v2. Missing files, malformed JSON, empty definitions, or schema mismatches are caught and reported cleanly via `InputError` without unhandled tracebacks.
- **First-Character Indexing**: Checking 151,000+ tokens on every step can be slow if done naively. Indexing tokens by their first character reduces candidate checks by 95%+ during literal, number, and function-name phases.
- **Bonus Capabilities Included**:
  - Custom BPE `encode()` and `decode()` implementation in `Vocabulary` using `vocab.json` and `merges.txt`.
  - Real-time step-by-step generation visualizer via `--verbose`.
  - Multi-model support via `--model <repo_id>`.

---

## Performance Analysis

- **Accuracy**: Achieves **100% accuracy** (11/11 on the public test suite, including arithmetic, greeting, string reversal, square root, and multi-parameter regex substitution).
- **JSON & Schema Compliance**: **100%** guaranteed by mathematical construction—no invalid token can ever be selected because its logit is masked to $-\infty$.
- **Speed**: Processes all 11 test prompts in ~15–45 seconds on standard CPU hardware (well below the 5-minute threshold).

---

## Challenges Faced

1. **Byte-Level BPE Encoding Artifacts (`Ġ`)**: Tokens in `vocab.json` do not store raw spaces or newlines directly; they use GPT-2's byte-to-Unicode mapping. Reversing this mapping accurately was essential so that tokens containing spaces (like `", "` or string arguments) matched the FSM's character expectations.
2. **Distinguishing `number` (float) vs `integer` in Python Evaluation**: Standard JSON treats `2` and `2.0` identically, but Python's `json.loads` parses `2` as `int` and `2.0` as `float`. Because downstream callers (`assert isinstance(a, float)`) expect Python `float` for `"number"` parameters, our `VALUE_NUMBER` state enforces a decimal point and fractional digit for `"number"` while forbidding it for `"integer"`.
3. **Escaped Characters in Regex & String Prompts**: Prompts requesting regex patterns (e.g., `\d+`, `\bcat\b`) or embedded quotes require proper JSON escaping (`\\d+`, `\"`). Tracking `_prev_was_backslash` in `VALUE_STRING` prevents escaped quotes from prematurely terminating string values.

---

## Testing Strategy

- **Unit Tests (`tests/test_constraints.py`, `tests/test_decoder.py`)**:
  - Tests every FSM phase and transition in isolation (`number` vs `integer`, `string` escaping, `boolean` literals, snapshot immutability in `accepts()`).
  - Tests `ConstrainedDecoder` with a deterministic `FakeVocab` and synthetic logit functions (`make_logits_fn`) to verify that uniform logits still yield 100% valid JSON and biased logits steer function selection accurately without loading the 1.2 GB neural network.
- **End-to-End Integration Testing**:
  - Verified full pipeline execution against `data/input/functions_definition.json` and `data/input/function_calling_tests.json` with `Qwen/Qwen3-0.6B`.
  - Tested error handling on missing files, corrupted JSON files, and empty arrays.

---

## Example Usage

### Default Run
```bash
uv run python -m src
```

### Custom Input/Output with Verbose Constrained-Decoding Visualization
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json \
  --verbose
```

Example output in `data/output/function_calls.json`:
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

---

## Resources

- [Outlines: Guided Text Generation (Willard & Louf, 2023)](https://arxiv.org/abs/2307.09702) — Foundational paper on FSM-guided constrained decoding for LLMs.
- [Qwen3 Technical Report & Hugging Face Model Card (`Qwen/Qwen3-0.6B`)](https://huggingface.co/Qwen/Qwen3-0.6B)
- [JSON Specification (RFC 8259)](https://datatracker.ietf.org/doc/html/rfc8259)
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/)

### AI Usage
AI tools were used during development for:
- Reviewing GPT-2 / Qwen byte-to-Unicode BPE vocabulary decoding tables.
- Designing edge-case unit tests for string escaping and numeric type constraints (`number` vs `integer`).
- Formatting documentation and verifying compliance with `flake8` and `mypy --strict` typing standards.
