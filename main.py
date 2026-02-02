from transformers import pipeline

# -------------------------------
# Masked Language Modeling (MLM)
# -------------------------------
mlm = pipeline("fill-mask", model="bert-base-uncased")

mlm_sentence = "Artificial [MASK] is transforming the world."
mlm_result = mlm(mlm_sentence)

print("Masked Language Modeling Output:")
for res in mlm_result[:3]:
    print(res["sequence"], "| Score:", round(res["score"], 4))

# -------------------------------
# Causal Language Modeling (CLM)
# -------------------------------
clm = pipeline("text-generation", model="gpt2")

clm_sentence = "Artificial Intelligence is transforming"
clm_result = clm(clm_sentence, max_length=10, num_return_sequences=1)

print("\nCausal Language Modeling Output:")
print(clm_result[0]["generated_text"])