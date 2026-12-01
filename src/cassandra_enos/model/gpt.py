"""The dense decoder-only transformer (FR-MOD-01 to FR-MOD-04, FR-MOD-06).

The baseline uses rotary position embeddings, QK-norm, RMSNorm, ReLU-squared
MLPs, untied input and output embeddings, zero-initialised projections, value
embeddings and a logit soft-cap. Each one is switched by a field of
``ModelConfig``, so an ablation changes a config and not this file.

Attention is PyTorch's own ``scaled_dot_product_attention``. Nothing here
depends on FP8, Flash Attention 3 or a custom GPU kernel.

The techniques come from the public recipes named in the roadmap. This code
is written for this repository. Its initialisation scales are starting
points that have not been validated by a GPU run.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from cassandra_enos.config import ModelConfig

_ROTARY_BASE = 10000.0


def rms_norm(x: Tensor) -> Tensor:
    """RMSNorm without learned parameters."""
    return F.rms_norm(x, [x.size(-1)])


class Norm(nn.Module):
    """The block normalisation: parameter-free RMSNorm, or LayerNorm as the alternative."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layer_norm = (
            nn.LayerNorm(config.width, bias=False) if config.norm == "layernorm" else None
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.layer_norm is None:
            return rms_norm(x)
        out: Tensor = self.layer_norm(x)
        return out


def _weight(module: nn.Linear | nn.Embedding) -> nn.Parameter:
    weight = module.weight
    assert isinstance(weight, nn.Parameter)
    return weight


def rotary_tables(context_length: int, head_dim: int) -> tuple[Tensor, Tensor]:
    """Cosine and sine tables of shape (context_length, head_dim / 2)."""
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    frequencies = _ROTARY_BASE**-exponents
    angles = torch.outer(torch.arange(context_length, dtype=torch.float32), frequencies)
    return angles.cos(), angles.sin()


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each (first half, second half) pair of ``x`` by its position's angle.

    ``x`` is (batch, heads, time, head_dim); the tables are (time, head_dim / 2).
    """
    half = x.size(-1) // 2
    first, second = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((first * cos + second * sin, second * cos - first * sin), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, *, has_value_embedding: bool) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.qk_norm = config.qk_norm
        width = config.width
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        # How strongly this layer mixes the token's value embedding into its values.
        self.value_gate = nn.Parameter(torch.ones(())) if has_value_embedding else None

    def _split(self, x: Tensor) -> Tensor:
        batch, time, _ = x.shape
        return x.view(batch, time, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, x: Tensor, value_embedding: Tensor | None, rotary: tuple[Tensor, Tensor] | None
    ) -> Tensor:
        batch, time, width = x.shape
        q, k, v = self._split(self.query(x)), self._split(self.key(x)), self._split(self.value(x))
        if value_embedding is not None and self.value_gate is not None:
            v = v + self.value_gate.to(v.dtype) * self._split(value_embedding)
        if self.qk_norm:
            q, k = rms_norm(q), rms_norm(k)
        if rotary is not None:
            cos, sin = rotary
            q, k = apply_rotary(q, cos[:time], sin[:time]), apply_rotary(k, cos[:time], sin[:time])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, time, width)
        out: Tensor = self.proj(y)
        return out


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.mlp_ratio * config.width
        self.fc = nn.Linear(config.width, hidden, bias=False)
        self.proj = nn.Linear(hidden, config.width, bias=False)
        self.relu_squared = config.activation == "relu2"

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc(x)
        x = F.relu(x).square() if self.relu_squared else F.gelu(x)
        out: Tensor = self.proj(x)
        return out


class Block(nn.Module):
    def __init__(self, config: ModelConfig, *, has_value_embedding: bool) -> None:
        super().__init__()
        self.norm_attention = Norm(config)
        self.attention = CausalSelfAttention(config, has_value_embedding=has_value_embedding)
        self.norm_mlp = Norm(config)
        self.mlp = MLP(config)

    def forward(
        self, x: Tensor, value_embedding: Tensor | None, rotary: tuple[Tensor, Tensor] | None
    ) -> Tensor:
        x = x + self.attention(self.norm_attention(x), value_embedding, rotary)
        out: Tensor = x + self.mlp(self.norm_mlp(x))
        return out


def value_embedding_table(layer: int, depth: int, tables: int) -> int | None:
    """Which value-embedding table feeds ``layer``: table i feeds layers i and depth-1-i."""
    if layer < tables:
        return layer
    if layer >= depth - tables:
        return depth - 1 - layer
    return None


class GPT(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        width = config.width

        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = (
            nn.Embedding(config.context_length, width) if config.position == "learned" else None
        )
        self.value_embeddings = nn.ModuleList(
            nn.Embedding(vocab_size, width) for _ in range(config.value_embedding_tables)
        )
        self._value_table = [
            value_embedding_table(layer, config.depth, config.value_embedding_tables)
            for layer in range(config.depth)
        ]
        self.norm_in = Norm(config)
        self.blocks = nn.ModuleList(
            Block(config, has_value_embedding=self._value_table[layer] is not None)
            for layer in range(config.depth)
        )
        self.norm_out = Norm(config)
        self.unembedding = nn.Linear(width, vocab_size, bias=False)
        if config.tied_embeddings:
            self.unembedding.weight = self.token_embedding.weight

        if config.position == "rotary":
            cos, sin = rotary_tables(config.context_length, config.head_dim)
            self.register_buffer("rotary_cos", cos, persistent=False)
            self.register_buffer("rotary_sin", sin, persistent=False)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialise every parameter from the global random state."""
        config = self.config
        width = config.width
        # A tied table doubles as the output layer, so it starts small.
        nn.init.normal_(self.token_embedding.weight, std=0.02 if config.tied_embeddings else 1.0)
        if self.position_embedding is not None:
            nn.init.normal_(self.position_embedding.weight, std=1.0)
        for table in self.value_embeddings:
            assert isinstance(table, nn.Embedding)
            nn.init.normal_(table.weight, std=width**-0.5)
        residual_std = 0.02 / (2 * config.depth) ** 0.5
        for block in self.blocks:
            assert isinstance(block, Block)
            for layer in (block.attention.query, block.attention.key, block.attention.value):
                nn.init.normal_(layer.weight, std=width**-0.5)
            nn.init.normal_(block.mlp.fc.weight, std=width**-0.5)
            for layer in (block.attention.proj, block.mlp.proj):
                if config.zero_init_projections:
                    nn.init.zeros_(layer.weight)
                else:
                    nn.init.normal_(layer.weight, std=residual_std)
        if not config.tied_embeddings:
            if config.zero_init_projections:
                nn.init.zeros_(self.unembedding.weight)
            else:
                nn.init.normal_(self.unembedding.weight, std=0.02)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Every parameter, in exactly one optimizer group (FR-TRN-01).

        matrix: the weight matrices inside the blocks, trained with Muon.
        embedding, unembedding, scalar: trained with AdamW.
        """
        groups: dict[str, list[nn.Parameter]] = {
            "matrix": [],
            "embedding": [],
            "unembedding": [_weight(self.unembedding)],
            "scalar": [],
        }
        if not self.config.tied_embeddings:
            groups["embedding"].append(_weight(self.token_embedding))
        if self.position_embedding is not None:
            groups["embedding"].append(_weight(self.position_embedding))
        groups["embedding"].extend(
            _weight(table) for table in self.value_embeddings if isinstance(table, nn.Embedding)
        )
        for name, parameter in self.blocks.named_parameters():
            groups["matrix" if parameter.ndim == 2 else "scalar"].append(parameter)
            assert parameter.ndim in (0, 1, 2), name
        for norm in (self.norm_in, self.norm_out):
            groups["scalar"].extend(norm.parameters())
        return groups

    def forward(
        self, tokens: Tensor, targets: Tensor | None = None, *, reduction: str = "mean"
    ) -> Tensor:
        """Logits for ``tokens``, or the cross-entropy loss when ``targets`` is given."""
        _, time = tokens.shape
        if time > self.config.context_length:
            raise ValueError(
                f"sequence of {time} tokens exceeds the context length {self.config.context_length}"
            )
        x = self.token_embedding(tokens)
        if self.position_embedding is not None:
            x = x + self.position_embedding(torch.arange(time, device=tokens.device))
        x = self.norm_in(x)

        rotary: tuple[Tensor, Tensor] | None = None
        if self.config.position == "rotary":
            rotary = (self.get_buffer("rotary_cos"), self.get_buffer("rotary_sin"))
        tables = [table(tokens) for table in self.value_embeddings]
        for block, table_index in zip(self.blocks, self._value_table, strict=True):
            x = block(x, None if table_index is None else tables[table_index], rotary)

        logits: Tensor = self.unembedding(self.norm_out(x))
        cap = self.config.logit_softcap
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        if targets is None:
            return logits
        # Under autocast, cross_entropy computes in fp32 whatever the logits' type.
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction
        )
