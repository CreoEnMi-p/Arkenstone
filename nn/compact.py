
"""Expand the native ASP2 475-byte observation using the run's catalog."""

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import (NOBLE_START, PLAYER_START, RAW_WIDTH, PHYSICS_WIDTH, SELF_RESERVE_START)

_BYTES_CARDS = NOBLE_START
_BYTES_NOBLES = 2 * _BYTES_CARDS
_BYTES_PLAYERS = _BYTES_NOBLES + PLAYER_START - NOBLE_START
_BYTES_BANK = _BYTES_PLAYERS + 30
_BYTES_PHYSICS = _BYTES_BANK + 20
_BYTES_CLOCK = _BYTES_PHYSICS + 16 * _BYTES_CARDS
_BYTES_TIERS = _BYTES_CLOCK + 24
COMPACT_BYTES = _BYTES_TIERS + 72
_TARGET = 15


def _integers(data):
    # The wire is always little-endian. An int32 left shift also sign-extends
    # the high byte of a four-byte estimate when the result becomes negative.
    result = data[..., 0].int()
    for byte in range(1, data.shape[-1]):
        result = result | (data[..., byte].int() << (8 * byte))
    return result


def _scaled(values, denominator):
    # Match Rust's integer -> f64 division -> f32 rounding, including /100
    # at late turns and the variable unseen-tier denominators.
    return (values.double() / denominator).float()


def _rows(raw, physics=None):
    if physics is None:
        return F.pad(raw, (0, RAW_WIDTH + PHYSICS_WIDTH - raw.shape[-1]))
    return torch.cat((F.pad(raw, (0, RAW_WIDTH - raw.shape[-1])),
                      F.pad(physics, (0, PHYSICS_WIDTH - physics.shape[-1]))), dim=-1)


class CompactExpansion(nn.Module):
    def __init__(self, catalog, *, physics, color, device):
        super().__init__()
        self.physics = physics
        self.color = color
        self.register_buffer("cards", torch.tensor(
            [[0] * 7, *([card.points, card.color, *card.cost] for card in catalog.cards)],
            dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("nobles", torch.tensor(
            [[0] * 6, *([noble.points, *noble.requirements] for noble in catalog.nobles)],
            dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("colors", torch.arange(5, device=device), persistent=False)
        self.register_buffer("levels", torch.arange(1, 4, device=device), persistent=False)

    def forward(self, wire):
        count = wire.shape[0]
        ids = wire[:, :_BYTES_CARDS].long()
        cards = self.cards[ids]
        meta = wire[:, _BYTES_CARDS:_BYTES_NOBLES]
        card_present = meta != 0
        card_known = ids != 0
        card_colors = (cards[..., 1:2] == self.colors) & card_known[..., None]
        card_raw = torch.cat((card_present[..., None], (meta[..., None] & 3) == self.levels,
                              card_known[..., None], (meta[..., None] & 4) != 0, (meta[..., None] & 8) != 0,
                              _scaled(cards[..., :1], _TARGET), card_colors, _scaled(cards[..., 2:], 10)), -1)
        players = wire[:, _BYTES_PLAYERS:_BYTES_BANK].reshape(count, 2, 15).int()
        held, bonuses = players[..., :5], players[..., 6:11]
        player_raw = torch.cat((torch.ones_like(players[..., :1]), _scaled(players[..., :11], 10),
                                _scaled(players[..., 11:12], _TARGET), _scaled(players[..., 12:13], 20),
                                _scaled(players[..., 13:14], 3), _scaled(players[..., 14:15], PLAYER_START - NOBLE_START)), -1)
        noble_ids = wire[:, _BYTES_NOBLES:_BYTES_PLAYERS].long()
        nobles = self.nobles[noble_ids]
        requirements = nobles[..., 1:]
        noble_present = noble_ids != 0
        noble_raw = torch.cat((noble_present[..., None], _scaled(nobles[..., :1], _TARGET),
                               _scaled(requirements, 5)), -1)
        missing = (requirements[:, :, None, :] - bonuses[:, None]).clamp_min(0)
        if self.physics:
            estimates = _integers(wire[:, _BYTES_PHYSICS:_BYTES_CLOCK].reshape(count, _BYTES_CARDS, 4, 4))
            clocks = _integers(wire[:, _BYTES_CLOCK:_BYTES_TIERS].reshape(count, 2, 3, 4))
            progress_present = (clocks[:, :, 1:2] != -10) & (clocks[:, :1, 1:2] != -10)
            card_rows = _rows(card_raw, _scaled(estimates, 10))
            player_rows = _rows(player_raw, torch.cat((_scaled(clocks[..., :2], 10),
                                _scaled((_TARGET - players[..., 11:12]).clamp_min(0), _TARGET),
                                _scaled(clocks[..., 2:], 10), progress_present), -1))
            noble_rows = _rows(noble_raw, _scaled(missing.flatten(2), 5))
        else:
            card_rows, player_rows, noble_rows = _rows(card_raw), _rows(player_raw), _rows(noble_raw)
        bank = wire[:, _BYTES_BANK:_BYTES_PHYSICS]
        bank_raw = torch.cat((torch.ones_like(bank[:, :1]), _scaled(bank[:, :6], 7), _scaled(bank[:, 6:9], 40),
                              bank[:, 9:10] == self.colors, _scaled(_integers(bank[:, 10:12])[:, None], 100),
                              bank[:, 12:13], torch.ones_like(bank[:, :1]), _scaled(bank[:, 13:14], 2),
                              _scaled(bank[:, 14:20], 10)), -1)
        if self.color:
            tiers = _integers(wire[:, _BYTES_TIERS:].reshape(count, 3, 12, 2))
            tier_count = tiers[..., 0].clamp_min(1)
            bank_raw = torch.cat((bank_raw, _scaled(tiers[..., 1], tier_count)), -1)
        board = torch.cat((card_rows, noble_rows, player_rows, _rows(bank_raw)[:, None]), 1)
        if not self.color:
            return board
        market = cards[:, :SELF_RESERVE_START, 2:]
        market_scale = ids[:, :SELF_RESERVE_START].ne(0).sum(1, keepdim=True).clamp_min(1) * 10
        noble_scale = noble_present.sum(1, keepdim=True).clamp_min(1) * 5
        shortfall = (market[:, :, None, :] - (bonuses + held)[:, None]).clamp_min(0).sum(1)
        colors = self.colors[:, None] == self.colors
        color_raw = torch.cat((torch.ones_like(colors[:, :1]).expand(count, -1, -1),
                               colors.expand(count, -1, -1), _scaled(bank[:, :5, None], 7),
                               _scaled(held.transpose(1, 2), 10), _scaled(bonuses.transpose(1, 2), 10),
                               _scaled(market.sum(1), market_scale)[..., None],
                               _scaled(shortfall.transpose(1, 2), market_scale[..., None]),
                               _scaled(requirements.sum(1), noble_scale)[..., None],
                               _scaled(missing.sum(1).transpose(1, 2), noble_scale[..., None]),
                               _scaled(tiers[..., 2:7].transpose(1, 2), tier_count[:, None]),
                               _scaled(tiers[..., 7:].transpose(1, 2), 10 * tier_count[:, None])), -1)
        return torch.cat((board, _rows(color_raw)), 1)
