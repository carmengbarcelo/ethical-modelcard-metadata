# Ethical Metadata from AI Model Cards: Schema Design, Extraction, and Coverage Analysis

This repository provides the data, prompts, scripts, and analysis notebooks accompanying the research manuscript *Ethical Metadata from AI Model Cards: Schema Design, Extraction, and Coverage Analysis*.

The study investigates how ethical information is documented in Hugging Face Model Cards and whether it can be represented and extracted systematically. It proposes an ethical metadata schema, refines it through expert assessment, uses a large language model (LLM) to extract structured information from Model Cards, and evaluates both extraction correctness and the coverage of ethical information in the resulting corpus.

## Research scope

The study addresses three research questions:

- **RQ1 — Schema suitability:** Is the proposed ethical metadata schema suitable for documenting the ethical characteristics of AI models?
- **RQ2 — Extraction reliability:** Can LLMs reliably extract the proposed metadata from unstructured Model Cards?
- **RQ3 — Metadata coverage:** To what extent do existing Model Cards document the ethical characteristics represented by the schema?

The initial schema was assessed by ten experts (five from academia and five from industry). The revised schema contains **17 properties grouped into six ethical dimensions**:

| Ethical dimension | Properties |
| --- | ---: |
| Fairness, Bias and Societal Impact | 4 |
| Environmental Sustainability | 3 |
| Explainability and Transparency | 2 |
| Privacy | 3 |
| Safety and Robustness | 3 |
| Accountability | 2 |

The property definitions and expected JSON structure are specified in [`prompts/extraction_template.json`](prompts/extraction_template.json).

## Corpus and study workflow

The source corpus was collected from the **20,000 most-downloaded models on Hugging Face on 6 November 2026**. The principal processing stages were:

| Processing stage | Model Cards |
| --- | ---: |
| Models selected on Hugging Face | 20,000 |
| Models with an available Model Card | 19,143 |
| Model Cards excluded because they contained YAML metadata only | 354 |
| Model Cards submitted for ethical metadata extraction | 18,789 |
| Extraction outputs excluded because of incomplete or structurally invalid results | 3 |
| **Model Cards included in the final analysis** | **18,786** |

Model Cards containing descriptive text were retained in their original Markdown form, including any YAML front matter. The filtering procedure excludes only cards that contain an initial YAML metadata block without additional descriptive text; it does not impose a minimum document length.

The revised schema was populated using **Qwen3.5-27B**. Documents exceeding an 8,000-token input budget, including the prompt and schema, were processed in fragments and their property-level outputs were combined. Missing or unsupported information was represented as `Not provided`. Extraction outputs were subsequently assessed using **GPT-6.1 Terra** as an LLM-based evaluator. Its agreement with two independent human annotators was examined on a stratified sample of 100 Model Cards before applying the evaluator to the full corpus.

## Repository structure

```text
.
├── data/
│   ├── full_corpus/
│   │   ├── model_inventory.csv
│   │   ├── top20000_model_cards.zip
│   │   ├── extracted_metadata.json
│   │   └── llm_evaluations.zip
│   └── validation_sample/
│       ├── validation_sample.csv
│       ├── 100_model_cards/
│       ├── 100_extracted_metadata/
│       ├── human_annotator_1_evaluations.csv
│       ├── human_annotator_2_evaluations.csv
│       └── llm_gpt-6.1-terra_evaluations.csv
├── notebooks/
│   ├── model_cards_preprocessing.ipynb
│   ├── annotator_agreement.ipynb
│   └── coverage_analysis.ipynb
├── prompts/
│   ├── extraction_prompt.txt
│   ├── extraction_template.json
│   ├── evaluation_prompt.txt
│   └── evaluation_template.json
├── scripts/
│   ├── collect_model_cards.py
│   ├── extract_ethical_metadata.py
│   └── evaluate_extractions.py
├── requirements.txt
└── README.md
```

### Data files

The full-corpus artifacts are located in `data/full_corpus/`; the manually annotated subset is under `data/validation_sample/`.

- **`model_inventory.csv`** records the original model ranking and inclusion/exclusion status for all 20,000 selected models. It is the curated research inventory, not the complete metadata CSV created by the collection script.
- **`top20000_model_cards.zip`** contains a single JSON file, `top20000_model_cards.json`, mapping 19,143 Hugging Face model identifiers to the original Model Card text. It represents the frozen corpus used for preprocessing. **See the redistribution notice below before publishing or reusing this archive.**
- **`extracted_metadata.json`** contains the consolidated, structured outputs of Qwen3.5-27B for the 18,786 Model Cards included in the final analysis.
- **`llm_evaluations.zip`** contains `llm_evaluations.csv`, with 319,362 binary (`yes`/`no`) judgments, one for each Model Card–property pair.
- **`validation_sample/`** contains the 100-card validation subset, its Qwen outputs, and the evaluations provided by two human annotators and the LLM evaluator.

The `prompts/` directory contains the extraction and evaluation instructions and their respective JSON templates. The 17 properties in the revised schema are represented consistently across the scripts and analysis notebooks.

## Installation

Use Python **3.11 or newer**. From the repository root:

```bash
git clone https://github.com/carmengbarcelo/ethical-modelcard-metadata.git
cd ethical-modelcard-metadata
python -m venv .venv
```

Activate the virtual environment (on macOS/Linux, `source .venv/bin/activate`; on Windows PowerShell, `.venv\Scripts\Activate.ps1`), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency file includes the libraries needed for all three scripts and notebooks. The Qwen extraction step additionally requires **CUDA-capable GPU hardware**, BF16 support, and sufficient GPU memory. Install a PyTorch build appropriate for the local CUDA environment; installing the Python packages alone does not provide GPU capability. The original extraction setup used two GPUs with memory caps of 36 GiB and 38 GiB.

The specified dependency ranges are intended to support execution; they are not a complete lockfile for the original computational environment. Re-running inference or API-based evaluation does not guarantee byte-for-byte identical outputs.

## Reproducing the analyses

The notebooks use paths relative to the repository and can be launched with:

```bash
jupyter lab
```

Run the notebooks as needed:

| Notebook | Purpose | Required inputs |
| --- | --- | --- |
| [`model_cards_preprocessing.ipynb`](notebooks/model_cards_preprocessing.ipynb) | Reproduce the YAML-only filtering, verify the corpus inventory, and optionally classify cards by token length. | `model_inventory.csv`, `top20000_model_cards.zip` |
| [`annotator_agreement.ipynb`](notebooks/annotator_agreement.ipynb) | Calculate pairwise Cohen's kappa between the two human annotators and the LLM evaluator, including a separate analysis of substantive extractions. | Validation evaluations, `extracted_metadata.json`, evaluation template |
| [`coverage_analysis.ipynb`](notebooks/coverage_analysis.ipynb) | Reproduce RQ2 correctness statistics and RQ3 ethical metadata coverage, including the three publication figures. | `extracted_metadata.json`, `llm_evaluations.zip` |

The quantitative analyses in `annotator_agreement.ipynb` and `coverage_analysis.ipynb` use the published consolidated results and **do not require running Qwen or making OpenAI API requests**. The coverage notebook saves its figures as PDF and PNG in a generated `figures/` directory.

The preprocessing notebook reads the Model Card archive directly, without manual extraction, and writes intermediate files to `top20000_huggingface/subsets/`. Token-based routing is optional and disabled by default; enabling it requires loading the Qwen processor. These intermediate files should not be committed as additional copies of the original corpus.

### Re-running collection and extraction

The following commands describe the available pipeline; they are **not prerequisites** for reproducing the published quantitative figures.

Collect a new, small sample of Model Cards:

```bash
python scripts/collect_model_cards.py --limit 10 --output-dir test_collection
```

Running the collection script without `--limit` selects 20,000 models. Because Hugging Face rankings and Model Cards change over time, a new collection does **not** recreate the 6 November 2026 snapshot. For the historical analysis, use the archived corpus and inventory instead.

After running the preprocessing notebook, a GPU-enabled environment can extract ethical metadata from the locally filtered corpus:

```bash
python scripts/extract_ethical_metadata.py --limit 5
```

This script supports `--mode auto`, `--mode short`, and `--mode long`. The short mode uses the original line-based splitting approach if a card exceeds the input budget; the long mode uses structure-aware splitting and per-fragment checkpoints. By default, the script reads `top20000_huggingface/subsets/20k_model_cards_filtered_yaml.json` and writes new per-model JSON outputs to `top20000_huggingface/extractions/`, leaving the archived research outputs untouched. See `--help` for model, input, output, and GPU memory settings.

### Re-running the LLM-based evaluation

The evaluation script uses the 100-card validation set by default. To prepare requests **without making API calls**:

```bash
python scripts/evaluate_extractions.py prepare
```

To submit those requests and retrieve the responses:

```bash
python scripts/evaluate_extractions.py submit
python scripts/evaluate_extractions.py status
python scripts/evaluate_extractions.py collect
```

Only `submit` starts a paid OpenAI Batch API evaluation. Set the `OPENAI_API_KEY` environment variable before using the API, and do not store credentials in the repository. The script also provides `retry` and `merge` commands for incomplete batch results. Run `python scripts/evaluate_extractions.py <command> --help` for the relevant options, including custom data paths for the full corpus.

The published evaluation files are provided to reproduce the manuscript's analysis without repeating these API calls. Fresh model outputs or evaluator judgments may differ from the historical results.

## Interpreting the results

For the 18,786 Model Cards in the final corpus, the LLM evaluator returned a positive judgment for **93.63%** of the 319,362 property-level responses. This figure includes correctly assigned `Not provided` values. When only responses containing extracted information were considered, the positive-judgment rate was **44.81%**. The distinction is important: the overall figure should not be interpreted as accuracy measured against a fully human-annotated gold standard.

Ethical metadata coverage was also limited. On average, **1.35 of the 17 properties** were populated per Model Card, and **42.85%** of Model Cards had no populated properties. These measures describe information *identified by the extraction pipeline* and may differ from the full amount of ethically relevant information present in the source documents.

For detailed results, definitions, and methodological limitations, refer to the accompanying manuscript and the explanatory text in the notebooks.

## Data provenance and redistribution

Model Cards are third-party documents published by their respective authors on Hugging Face. Their availability on the Hub does not, by itself, establish permission to redistribute every document in a separate archive. **Any public release of `top20000_model_cards.zip` should follow a review of the applicable licenses, attribution requirements, and redistribution conditions.** Where redistribution is not authorized, the inventory and source-model identifiers can be retained without publishing the full texts.

The generated extraction outputs and evaluation data should be distinguished from the underlying Model Card texts. No license for this repository or its contents is implied unless explicitly stated in a separate license file.

## Citation

If you use the schema, code, or data, please cite the accompanying manuscript:

*Ethical Metadata from AI Model Cards: Schema Design, Extraction, and Coverage Analysis.* **Manuscript in preparation; bibliographic details and DOI will be added when available.**

When using the original Model Card texts, also acknowledge their respective source repositories and authors, subject to their terms of use.
