"""Route messages with the mean-pooled head: python mean_pooled_example.py <repo folder> "message" ..."""
import sys, torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer
folder = sys.argv[1]
tok, model = AutoTokenizer.from_pretrained(folder), AutoModel.from_pretrained(folder, dtype=torch.float32).eval()
with safe_open(f"{folder}/head_mean_pooled.safetensors", framework="pt") as f:
    weight, routes = f.get_tensor("weight"), f.metadata()["routes"].split(",")
for text in sys.argv[2:]:
    enc = tok(text, return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**enc).last_hidden_state[0].double()   # final-norm hidden state, tokens x 1024
    mask = enc["attention_mask"][0].double()[:, None]
    mean = (hidden * mask).sum(0) / mask.sum()               # mean over the attention mask
    print(routes[(mean @ weight.T).argmax()], "|", text)
