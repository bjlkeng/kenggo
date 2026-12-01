"""Population policy with an optional ordered recent-move input pathway."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from kenggo.encoding import INPUT_KEYS, SCALARS, array_schema
from kenggo.go import PASS, SIZE
from kenggo.kgs_source import RANKS


@dataclass(frozen=True)
class ModelConfig:
    blocks: int = 8
    channels: int = 128
    rank_conditioned: bool = True
    history_input: int = 0
    history: int = 0
    target_rank_only: bool = False

    def __post_init__(self):
        if type(self.blocks) is not int or not 1 <= self.blocks <= 16:
            raise ValueError("Use between 1 and 16 residual blocks")
        if type(self.channels) is not int or not 16 <= self.channels <= 256 or self.channels % 8:
            raise ValueError("Use 16 to 256 channels in multiples of eight")
        if type(self.rank_conditioned) is not bool:
            raise ValueError("Rank conditioning must be a boolean")
        if (type(self.target_rank_only) is not bool
                or self.target_rank_only and not self.rank_conditioned):
            raise ValueError("Target-rank-only models require rank conditioning")
        if (type(self.history_input) is not int or self.history_input not in (0, 64)
                or type(self.history) is not int or self.history not in (0, 8, 16, 32, 64)
                or self.history > self.history_input):
            raise ValueError("History requires a zero or 64-move input and a supported visible window")

    def to_dict(self):
        result = {"blocks": self.blocks, "channels": self.channels,
                  "rank_conditioned": self.rank_conditioned}
        if self.history_input:
            result.update(history_input=self.history_input, history=self.history)
        if self.target_rank_only:
            result["target_rank_only"] = True
        return result

    def accepts_dict(self, value):
        if value in (self.to_dict(), self.__dict__):
            return True
        return (not self.target_rank_only
                and value == {key: item for key, item in self.__dict__.items()
                              if key != "target_rank_only"})


def model_inputs(inputs, config):
    """Keep shared records intact while excluding opponent ranks at the model boundary."""
    if not config.target_rank_only:
        return inputs
    ranks, valid = inputs["ranks"], inputs["rank_valid"]
    if ranks.ndim != 2 or ranks.shape != valid.shape or ranks.shape[1] not in (1, 2):
        raise ValueError("Rank inputs require one target slot or two shared-record slots")
    return {**inputs, "ranks": ranks[:, :1], "rank_valid": valid[:, :1]}


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, board):
        residual = F.relu(self.norm1(self.conv1(board)))
        return F.relu(board + self.norm2(self.conv2(residual)))


class PopulationModel(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError("PopulationModel requires a ModelConfig")
        self.config = config
        channels = config.channels
        # Index zero is learned, including when both players have unknown ranks.
        self.rank_embedding = nn.Embedding(len(RANKS) + 1, 16)
        rank_count = 1 if config.target_rank_only else 2
        self.metadata = nn.Sequential(nn.Linear(2 * len(SCALARS) + 17 * rank_count, channels), nn.ReLU(),
                                      nn.Linear(channels, channels))
        self.stem = nn.Conv2d(4, channels, 3, padding=1, bias=False)
        self.stem_norm = nn.GroupNorm(8, channels)
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(config.blocks)))
        self.board_policy = nn.Conv2d(channels, 1, 1)
        self.pass_policy = nn.Linear(channels, 1)
        self.value = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 1), nn.Tanh())
        if config.history:
            self.history_stem = nn.Conv2d(config.history, channels, 3, padding=1, bias=False)
            self.history_metadata = nn.Linear(2 * config.history, channels, bias=False)
            nn.init.zeros_(self.history_stem.weight)
            nn.init.zeros_(self.history_metadata.weight)

    def _history(self, inputs):
        actions, colors, valid = (inputs[name] for name in
                                  ("history_actions", "history_colors", "history_valid"))
        if ((actions[valid] < 0).any() or (actions[valid] > PASS).any()
                or ((colors[valid] != -1) & (colors[valid] != 1)).any()
                or (actions[~valid] != -1).any() or (colors[~valid] != 0).any()
                or (valid[:, :-1] & ~valid[:, 1:]).any()):
            raise ValueError("History needs ordered left padding, signed colors and board or pass actions")
        if not self.config.history:
            return None
        actions, colors, valid = (value[:, -self.config.history:] for value in (actions, colors, valid))
        on_board = valid & (actions < PASS)
        planes = torch.zeros((*actions.shape, PASS), device=actions.device, dtype=torch.float32)
        planes.scatter_(2, actions.clamp(0, PASS - 1).long()[:, :, None],
                        (colors * on_board).float()[:, :, None])
        planes = planes.reshape(actions.shape[0], self.config.history, SIZE, SIZE)
        metadata = torch.cat(((colors * (valid & (actions == PASS))).float(), valid.float()), dim=1)
        return self.history_stem(planes) + self.history_metadata(metadata)[:, :, None, None]

    def forward(self, inputs):
        """Accept batched shared inputs; normalization belongs to the caller."""
        if set(inputs) != set(INPUT_KEYS) or any(not isinstance(v, torch.Tensor) for v in inputs.values()):
            raise ValueError("Model inputs must contain only the shared encoding tensors")
        board = inputs["board"]
        if board.ndim != 4 or board.shape[0] == 0:
            raise ValueError("Model inputs require a nonempty batch")
        batch = board.shape[0]
        dtypes = {"bool": torch.bool, "float32": torch.float32, "int16": torch.int16, "int8": torch.int8}
        rank_count = 1 if self.config.target_rank_only else 2
        for name, (dtype, shape) in array_schema(self.config.history_input, rank_count=rank_count).items():
            tensor = inputs[name]
            if tensor.shape != (batch,) + shape or tensor.dtype != dtypes[dtype] or tensor.device != board.device:
                raise ValueError(f"Invalid model input shape, dtype or device: {name}")
        history = self._history(inputs) if self.config.history_input else None
        legal = inputs["legal"]
        if not legal.any(dim=1).all():
            raise ValueError("Every policy observation must have a legal action")
        scalar_valid = inputs["scalar_valid"]
        scalars = torch.where(scalar_valid, inputs["scalars"], 0)
        if not torch.isfinite(scalars).all():
            raise ValueError("Visible metadata must be finite")
        rank_valid = inputs["rank_valid"] if self.config.rank_conditioned else torch.zeros_like(inputs["rank_valid"])
        ranks = torch.where(rank_valid, inputs["ranks"], 0).long()
        if ((ranks[rank_valid] < 1) | (ranks[rank_valid] > len(RANKS))).any():
            raise ValueError("Visible ranks must use the shared rank vocabulary")
        metadata = torch.cat((scalars, scalar_valid.float(), self.rank_embedding(ranks).flatten(1),
                              rank_valid.float()), dim=1)
        planes = torch.cat((board.float(), legal[:, :PASS].reshape(batch, 1, SIZE, SIZE).float()), dim=1)
        stem = self.stem(planes) + self.metadata(metadata)[:, :, None, None]
        if history is not None:
            stem = stem + history
        trunk = F.relu(self.stem_norm(stem))
        trunk = self.blocks(trunk)
        pooled = trunk.mean(dim=(2, 3))
        logits = torch.cat((self.board_policy(trunk).flatten(1), self.pass_policy(pooled)), dim=1)
        return logits.masked_fill(~legal, -torch.inf), self.value(pooled).squeeze(1)
