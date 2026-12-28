# cb-ai-online-interview-grading

Production scoring function for competency-based online interview answers.
It grades a transcribed answer on a 0–100 scale with an OpenAI model and
deterministic aggregation.

## Usage

```python
from semantic_relevance import semantic_relevance

score = semantic_relevance(
    question,            # interview question
    answer,              # transcription of the candidate's answer
    word_count,          # kept for interface compatibility
    category,            # competency being assessed
    answer_seconds=None, # video duration in seconds, None if unknown
)                        # -> int 0-100
```

Requires the `OPENAI_API_KEY` environment variable.

- **Blank answer:** scores 0 without an API call.
- **Invalid `answer_seconds`:** raises `ValueError`.
- **Failed or refused model call:** raises `RuntimeError`.

## Install

```bash
pip install -r online_grading/requirements.txt
```

## How the score is calculated

1. **Six criteria, one consolidated prompt.** One call scores six criteria independently, each with a score and a reason:
   - Relevance (REL)
   - Completeness (CMP)
   - Depth of Explanation (DEP)
   - Specificity (SPC)
   - Clarity & Coherence (ART)
   - Professional Knowledge & Tech Terms (TEC)

   The same call reports whether the answer contains a complete sentence.
2. **Three runs.** The call is repeated `GRADING_RUNS = 3` times in parallel.
   - Each criterion takes the median score across the runs.
   - The complete-sentence flag is decided by majority vote.
3. **Aggregation.** Each criterion score is multiplied by its correction factor and capped at 100. The weighted average is capped at 100 and rounded half up.

   | Criterion | REL | CMP | DEP | SPC | ART | TEC |
   |---|---|---|---|---|---|---|
   | Correction factor | 1.00 | 1.05 | 1.05 | 1.05 | 1.05 | 1.05 |
   | Weight (%) | 30 | 12.5 | 12.5 | 25 | 10 | 10 |
4. **Minimum score.** An answer with at least one complete sentence scores at least 10.
5. **Short-video cap.** When the known duration is below 20 seconds, the score is at most 30.

The overall score is never produced by the model. The prompt, schema and
aggregation match the R&D notebook the scoring rules were validated in.

## Tests

Offline tests use a fake OpenAI client, so they need no API key or network access:

```bash
python -m unittest discover -s tests -v
```
