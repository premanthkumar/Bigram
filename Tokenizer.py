import torch
import torch.nn as nn
from torch.nn import functional as fun 
import os

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "gpt_checkpoint.pt")
batch_size = 64
block_size = 64    
max_iters = 5000
eval_iters = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
dropout = 0.2
n_head = 6
n_layer = 6

torch.manual_seed(1000)

with open("Dataset/train.txt", 'r') as f:
    text = f.read()

char = sorted(list(set(text)))
vocab_size = len(char)

stoi = {ch:i for i,ch in enumerate(char)}
itos = {i:ch for i,ch in enumerate(char)}

encoder = lambda w: [stoi[i] for i in w]
decoder = lambda n: "".join([itos[i] for i in n])

data = torch.tensor(encoder(text),dtype=torch.long)

n = int(0.9*len(data))
train = data[:n]
val = data[n:]

def get_batch(split):

    data = train if split == "train" else val

    ix = torch.randint(len(data)-block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x,y = x.to(device) , y.to(device)
    return x,y

@torch.no_grad()
def estimate_loss():

    out = {}
    m.eval()
    for split in ["train","val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits,loss = m(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

def save_checkpoint(model, optimizer, scheduler, step, chars):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'step': step,
        'chars': chars,

        "config":{
            "batch_size": batch_size,
            "block_size": block_size,
            "max_iters": max_iters,
            "eval_iters": eval_iters,
            "learning_rate": learning_rate,
            "device": device,
            "n_embd": n_embd,
            "dropout": dropout,
            "n_head": n_head,
            "n_layer": n_layer
            }
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Checkpoint saved at step {step}.")

def load_checkpoint(model, optimizer=None, scheduler = None):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    step = checkpoint['step']
    print(f"Checkpoint loaded from step {step}.")
    return checkpoint ,step


class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias= False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))
        self.dropout = dropout

    def forward(self,x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        out = fun.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )
        return out


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads* head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        out =  torch.cat([h(x) for h in self.heads], dim = -1)
        out = self.proj(out)
        out = self.dropout(out)
        return out

class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd,4* n_embd), nn.ReLU(),nn.Linear(4*n_embd, n_embd),nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):

    def __init__(self,n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.lm1 = nn.LayerNorm(n_embd)
        self.lm2 = nn.LayerNorm(n_embd)

    def forward(self,x):
        x = x + self.sa(self.lm1(x))
        x = x + self.ffwd(self.lm2(x))
        return x

class GPT1(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size,n_embd)
        self.position_embeding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd , n_head = n_head)for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):

        B,T = idx.shape

        token_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embeding_table(torch.arange(T, device=device))
        x = token_emb + pos_emb
        x = self.blocks(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:

            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = fun.cross_entropy(logits,targets)

        return logits,loss

    @torch.no_grad()
    def generate(self,idx,max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = fun.softmax(logits,dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx,idx_next),dim = -1)

        return idx

def train(): 
    xb,yb = get_batch("train")
    model = GPT1()
    m = model.to(device)
    logits,loss = m(xb,yb)

    context = torch.zeros((1,1),dtype=torch.long,device = device)

    optimizer = torch.optim.AdamW(
        m.parameters(),
        lr=learning_rate,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_iters,
        eta_min=learning_rate * 0.1
    )

    start_step = 0

    if os.path.exists(CHECKPOINT_PATH):
        checkpoint, start_step = load_checkpoint(m, optimizer, scheduler)
        print(f"Resuming training from step {start_step}.")

    else:
        print("No checkpoint found. Starting training from scratch.")

    for steps in range(start_step, max_iters):

        if steps % eval_iters == 0:

            losses = estimate_loss()

            print(
                f"Step {steps}: "
                f"Train Loss: {losses['train']:.4f}, "
                f"Val Loss: {losses['val']:.4f}, "
                f"LR: {scheduler.get_last_lr()[0]:.6f}"
            )

        xb, yb = get_batch("train")

        logits, loss = m(xb, yb)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            m.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()
        if (steps + 1) % 500 == 0:
            save_checkpoint(
                m, optimizer, scheduler,
                steps + 1, char
            )

    # Save final checkpoint
    save_checkpoint(
        m, optimizer, scheduler,
        max_iters, char
    )


    print("Final Loss:", loss.item())
    m.eval()
    print(decoder(m.generate(context,max_new_tokens=900)[0].tolist()))


if __name__ == "__main__":
    train()