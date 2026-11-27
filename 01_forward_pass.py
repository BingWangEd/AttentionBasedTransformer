import torch

# Hugging Face transformers is a library that gives you three things for a few hundred thousand pretrained models:

# 1. Model architectures implemented in PyTorch — the actual nn.Module code for Qwen2, Llama, GPT-2, BERT, etc. Qwen2's attention, MLP, and RMSNorm layers all live in the library as readable Python.
# 2. Checkpoint loading — downloading weights from the Hub, caching them locally, and mapping the saved tensors onto the architecture's parameters.
# 3. Convenience layers on top — tokenizers, generate(), pipelines, training loops.
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
# model.eval() flips a boolean flag. This sets self.training = False on the module.
# A few layer types need to behave differently during training and inference.
model.eval()

# print(model.config)
# print(model)

prompt = "The capital of France is"
# "pt" = PyTorch. It tells the tokenizer to wrap the output in torch.Tensor
# inputs shape: [batch_size, sequence_length]. The batch dimension is added by return_tensors="pt"
inputs = tokenizer(prompt, return_tensors="pt")

# Inference never calls .backward(). No loss, no gradients, no optimizer step, no weight updates. 
# Nothing is recorded, nothing is pinned, and each layer's activations are freed the moment the following layer is done with them. 
# Set every op on a tensor with requires_grad=False, because you don't need to append a node to a graph recording the computed results.
# In other words, you don't need to track gradients for inference, and doing so would be wasteful, so torch.no_grad() ensures that
# it reduces memory usage and speeds up computation.
with torch.no_grad():
    # After the tokenizer converts it into token IDs, the transformer processes those IDs, and the model produces a score for every possible next token.
    outputs = model(**inputs)

# print("Input IDs:", inputs["input_ids"])
# print("Input shape:", inputs["input_ids"].shape)
# print("Logits shape:", outputs.logits.shape)

# Logits tensor have shape [batch_size, sequence_length, vocab_size]
next_token_logits = outputs.logits[0, -1, :]
# Because a causal LM computes a next-token prediction at every position, simultaneously:

# pos 0  'The'                      -> ' following'
# pos 1  'The capital'              -> ' of'
# pos 2  'The capital of'           -> ' Ber'
# pos 3  'The capital of France'    -> ' is'
# pos 4  'The capital of France is' -> ' Paris'

# if next_token_logits = outputs.logits[0, 1, :]
# then it would correspond to the next token prediction after seeing 'The capital'

# Convert the logits for the next token into probabilities using softmax
# Softmax converts the converts the model's arbitrary real-valued scores into a proper probability distribution over the vocabulary.
probs = torch.softmax(next_token_logits, dim=-1)
# print(probs[0].sum(dim=-1)) => 1.0001

# logits[0, -1, :] above already dropped the batch dim, so probs is 1-D [151936]
# and topk returns 1-D tensors of 10 scalars that .item() can unwrap
top_probs, top_ids = torch.topk(probs, k=10)
# print the top 10 token IDs and their probabilities
for token_id, prob in zip(top_ids, top_probs):
    token = tokenizer.decode([token_id.item()])
    print(repr(token), round(prob.item(), 4))
