"""Numerical test for response-position vocabulary projection; no model download."""
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM


torch.manual_seed(7)
model = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, attention_dropout=0.0))
ids = torch.randint(0, 128, (1, 20))
labels = ids.clone()
labels[:, :15] = -100
full = model(ids, labels=labels).loss
full.backward()
expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
model.zero_grad()
positions = torch.where(labels[0, 1:] != -100)[0]
logits = model(ids, logits_to_keep=positions).logits
sparse = F.cross_entropy(logits[0].float(), labels[0, positions + 1])
sparse.backward()
torch.testing.assert_close(full, sparse, rtol=1e-5, atol=1e-6)
for name, parameter in model.named_parameters():
    torch.testing.assert_close(expected[name], parameter.grad, rtol=1e-4, atol=1e-6)
print("Response-only loss and all parameter gradients match full masked cross entropy.")
