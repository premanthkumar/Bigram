
import torch
import Tokenizer as model_module
from Tokenizer import GPT1

CHECKPOINT_PATH = "Checkpoints/gpt_checkpoint.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

# Restore configuration
config = checkpoint["config"]

model_module.block_size = config["block_size"]
model_module.n_embd = config["n_embd"]
model_module.n_head = config["n_head"]
model_module.n_layer = config["n_layer"]
model_module.dropout = config["dropout"]

# Restore vocabulary
chars = checkpoint["chars"]

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

model_module.vocab_size = len(chars)

def encoder(text):
    return [stoi[ch] for ch in text]

def decoder(tokens):
    return "".join(itos[i] for i in tokens)

# Initialize architecture
m = GPT1().to(device)

# Load learned parameters
m.load_state_dict(checkpoint["model_state_dict"])

m.eval()

print("GPT loaded successfully!")
print(f"Vocabulary size: {len(chars)}")
print(f"Training step: {checkpoint['step']}")

# Generate text
prompt = input("\nEnter prompt: ")

context = torch.tensor(
    [encoder(prompt)],
    dtype=torch.long,
    device=device
)

with torch.no_grad():
    output = m.generate(context, max_new_tokens=1000)

print("\nGenerated text:")
print(decoder(output[0].tolist()))
