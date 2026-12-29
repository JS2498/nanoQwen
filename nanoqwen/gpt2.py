from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    max_position_embeddings: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    hidden_size: int = 768


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        assert config.hidden_size % config.n_head == 0

        # this block contains all 3: Q,K,V
        self.c_attn = nn.Linear(config.hidden_size, 3 * config.hidden_size)

        self.c_proj = nn.Linear(config.hidden_size, config.hidden_size)
        # Flag for scaling the proj layer by the no. of residual layers
        # this is done to make sure the SD inside residual terms remain close to 1
        self.c_proj.NANOGPT_SCALE_INIT = 1.0

        self.n_head = config.n_head
        self.hidden_size = config.hidden_size

        # not required for SDPA
        # self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1,1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # batch size, context length, embedding dims

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.hidden_size, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head)  # (B, T, nh, hs)
        q = q.view(B, T, self.n_head, C // self.n_head)
        v = v.view(B, T, self.n_head, C // self.n_head)

        # calculate attention
        q = q.transpose(1, 2)  # (B, nh, T, hs)
        k = k.transpose(1, 2)  # (B, nh, T, hs)
        v = v.transpose(1, 2)  # (B, nh, T, hs)

        # why is it q @ k^T
        # att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        # y = att @ v

        # flash attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # concatenate
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)

        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, 4 * config.hidden_size)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.hidden_size, config.hidden_size)
        # Flag for scaling the proj layer by the no. of residual layers
        # this is done to make sure the SD inside residual terms remain close to 1
        self.c_proj.NANOGPT_SCALE_INIT = 1.0

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.hidden_size)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))

        return x


class GPT2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.hidden_size),
                wpe=nn.Embedding(config.max_position_embeddings, config.hidden_size),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.hidden_size),
            )
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # weight sharing
        self.transformer.wte.weight = self.lm_head.weight

        # weights initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** (-0.5)
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):

        B, T = idx.shape
        assert (
            T <= self.config.max_position_embeddings
        ), f"Cannot forward sequence of length {T}. The max position embeddings is {self.config.max_position_embeddings}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)  # (B,T,d)
        pos_emb = self.transformer.wpe(pos)  # (T,d)

        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B,T,vocab_size)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1)
            )  # logits: (B*T, vocab_size)

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_name):
        """Load pretrained GPT-2 model weights from huggingface"""

        from transformers import GPT2LMHeadModel

        assert model_name in {"gpt2"}

        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, hidden_size=768),
            # 'gpt2-medium': dict(n_layer=24, n_head=16, n_embed=1024),
            # 'gpt2-large': dict(n_layer=36, n_head=20, n_embed=1280),
            # 'gpt2-xl': dict(n_layer=48, n_head=25, n_embed=1600)
        }[model_name]

        config_args["max_position_embeddings"] = 1024
        config_args["vocab_size"] = 50257

        config = GPTConfig(**config_args)
        model = cls(config)

        sd = model.state_dict()
        sd_keys = sd.keys()

        model_hf = GPT2LMHeadModel.from_pretrained(model_name)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = sd_hf.keys()

        # weigths that needs to be transposed since the original TF had a conv1D with [in,out] instead of [out,in] which is not used here
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]

        assert len(sd_keys_hf) == len(
            sd_keys
        ), f"mismatched keys: {len(sd_keys_hf)} vs {len(sd_keys)}"

        for k in sd_keys_hf:

            # for transposed ones copy the weights after transpose
            if any(k.endswith(w) for w in transposed):
                assert (
                    sd_hf[k].shape[::-1] == sd[k].shape
                ), f"mismatched shapes for key {k}: {sd_hf[k].shape} vs {sd[k].shape}"
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())

            else:
                assert (
                    sd_hf[k].shape == sd[k].shape
                ), f"mismatched shapes for key {k}: {sd_hf[k].shape} vs {sd[k].shape}"
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model
