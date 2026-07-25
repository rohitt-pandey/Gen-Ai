# Gen-AI: Large Language Model Experiments & Workflows

A collection of practical labs and implementations focused on working with Large Language Models (LLMs). This repository covers fundamental and advanced generative AI concepts, ranging from prompt engineering techniques to model fine-tuning and detoxification(AWS Gen Ai foundation course) .

## 📂 Repository Structure

The repository currently contains the following practical implementations:

*   **`Lab_1_summarize_dialogue.ipynb`**: An exploration of text generation using the pre-trained `FLAN-T5` model. It covers prompt engineering strategies including zero-shot, one-shot, and few-shot in-context learning to handle dialogue summarization.
*   **`Lab_3_fine_tune_model_to_detoxify_summaries...`**: Advanced workflow focused on fine-tuning an LLM to neutralize and detoxify generated content summaries for safer production deployment..

---

## 🛠️ Lab 1: Dialogue Summarization & Prompt Engineering

This lab demonstrates how changing the input structure (prompting) affects the output Quality and intent understanding of an LLM.

### Key Objectives
*   **Zero-Shot Inference:** Testing the raw capabilities of `google/flan-t5-base` with and without explicitly structured instruction headers.
*   **In-Context Learning:** Comparing the qualitative improvements gained by providing baseline examples inside the prompt (**One-Shot** and **Few-Shot** configurations).
*   **Generation Parameters:** Tuning inference hyper-parameters (`temperature`, `do_sample`, `max_new_tokens`) to control the model's creativity vs. determinism.

### Prerequisites & Dependencies
The notebooks are optimized to run on an AWS SageMaker compute instance (`ml.m5.2xlarge` with 8 vCPUs and 32 GiB RAM). 

Ensure the following core Python libraries are installed:
```bash
pip install --upgrade pip
pip install torch==2.5.1 torchdata==0.6.0 --quiet
pip install datasets==2.17.0 transformers==4.38.2 evaluate==0.4.0 rouge_score==0.1.2 peft==0.3.0 --quiet
