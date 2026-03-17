# LLM as a Judge

A Python framework for using Large Language Models (LLMs) to **automatically evaluate the quality of text summaries** — and then validating those LLM judgments against human scores using established classification metrics.

---

## Overview

Manual evaluation of AI-generated text is time-consuming and doesn't scale. This project addresses that by implementing the **"LLM-as-a-Judge"** pattern: an LLM scores summaries for quality, and those scores are validated against human-annotated ground truth to measure how reliable the LLM judge is.

### What It Does

1. **Reads evaluation data** — loads original texts with human quality scores from `prompts.json`
2. **Generates summaries** — produces summaries of each text using a summarizer model
3. **LLM judges quality** — an LLM evaluates each summary on a 0–1 scale for accuracy, completeness, and conciseness
4. **Validates the judge** — compares LLM scores against human scores using precision, recall, AUROC, and Cohen's Kappa

---

## Project Structure

```
llm-as-a-judge/
├── llm_as_a_judge.ipynb   # Main notebook with all code and examples
├── prompts.json           # Sample evaluation dataset (texts + human scores)
└── README.md              # This file
```

| File | Description |
|------|-------------|
| `llm_as_a_judge.ipynb` | Jupyter notebook containing the `LLMJudge` class, data loading utilities, validation pipeline, mock classes for testing, and a full usage example |
| `prompts.json` | JSON dataset of 6 sample texts with human-annotated quality scores (0–1 scale) |

---

## Key Components

### `LLMJudge` Class

The core evaluator that wraps any LLM model to judge summary quality.

```python
judge = LLMJudge(model)
score = judge.judge_summary(original_text, summary)  # Returns 0.0–1.0
```

- Prompts the LLM to rate summary quality on accuracy, completeness, and conciseness
- Returns a float score between 0 and 1

### Data Loading Utilities

```python
# Load texts and human scores from JSON
prompts = read_prompts_from_file('prompts.json')

# Generate summaries using any summarizer
summaries = generate_summaries(prompts, summarizer)
```

### Validation Pipeline

```python
results = validate_llm_judge(judge, summaries, threshold=0.5)
```

Computes four metrics comparing LLM scores to human scores:

| Metric | What It Measures |
|--------|-----------------|
| **Precision** | How many summaries the LLM rated as "good" were actually good |
| **Recall** | How many truly good summaries the LLM correctly identified |
| **AUROC** | Overall ability to distinguish good from poor summaries |
| **Cohen's Kappa** | Agreement between LLM and human, adjusted for chance |

---

## Getting Started

### Prerequisites

- **Python** 3.10+
- **Jupyter Notebook** or JupyterLab

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/aljebraschool/Build-Deploy-End-to-End-GenerativeAI-Projects.git
   cd "llm as a judge project"
   ```

2. **Install dependencies**

   ```bash
   pip install scikit-learn numpy
   ```

3. **Launch the notebook**

   ```bash
   jupyter notebook llm_as_a_judge.ipynb
   ```

### Quick Run (with Mock Models)

The notebook includes `MockLLM` and `MockSummarizer` classes so you can run the entire pipeline immediately — no API keys or real models needed.

Just open the notebook and **Run All Cells**. You'll see output like:

```
Validate Results:
precision : 0.0000
recall : 0.0000
auroc : 0.5000
cohen_kappa : 0.0000
```

> **Note:** Mock models return random scores, so metrics will be low. This is expected — replace with a real LLM to get meaningful results.

---

## Using Real Models

To use a real LLM instead of the mock, create a class with a `.generate(prompt)` method:

```python
class MyLLM:
    def generate(self, prompt: str) -> str:
        # Call your LLM API here (OpenAI, Gemini, Hugging Face, etc.)
        # Must return a string that can be parsed as a float (0.0–1.0)
        return "0.85"

# Then plug it in
judge = LLMJudge(MyLLM())
```

Similarly, for a real summarizer, create a class with a `.summarize(text)` method:

```python
class MySummarizer:
    def summarize(self, text: str) -> str:
        # Call your summarization model here
        return "Summary of the text..."
```

---

## Data Format

The `prompts.json` file follows this structure:

```json
[
    {
        "text": "The original text to be summarized.",
        "human_score": 0.85
    }
]
```

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | The original text passage |
| `human_score` | float (0–1) | Human-annotated quality score for ground truth comparison |

You can add your own entries to expand the evaluation dataset.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations and random number generation |
| `scikit-learn` | Classification metrics (precision, recall, AUROC, Cohen's Kappa) |

---

## License

This project is open source. See the repository's license file for details.
