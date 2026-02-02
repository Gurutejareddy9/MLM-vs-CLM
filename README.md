# MLM vs CLM (Masked vs Causal Language Modeling)

## Objective
The objective of this project is to understand and compare **Masked Language Modeling (MLM)** and **Causal Language Modeling (CLM)** by implementing simple examples using pretrained transformer models.

MLM predicts masked words using bidirectional context, while CLM predicts the next word using only past context.

---

## Concepts Covered

### Masked Language Modeling (MLM)
- Masks some tokens in the input sentence
- Predicts masked tokens using left and right context
- Used in BERT-based models
- Suitable for language understanding tasks

### Causal Language Modeling (CLM)
- Predicts the next token in a sequence
- Uses only previous tokens (left-to-right)
- Used in GPT-based models
- Suitable for text generation tasks

---

## Tools & Libraries
- Python
- Hugging Face Transformers
- Pretrained Models:
  - `bert-base-uncased`
  - `gpt2`

---

## How to Run

```bash
pip install -r requirements.txt
python mlm_vs_clm.py