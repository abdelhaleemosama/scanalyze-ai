"""Masked variable-length patch-to-series-to-study aggregation."""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class HierarchicalPatchAggregator(nn.Module):
    """Aggregate every valid patch and series without fixed evidence limits."""

    def __init__(self, feature_dim: int):
        super().__init__()
        hidden_dim = max(64, feature_dim // 2)
        self.patch_attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.series_attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        patch_features: torch.Tensor,
        patch_series_index: torch.Tensor,
        patch_mask: torch.Tensor,
        series_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, patch_count, feature_dim = patch_features.shape
        series_count = series_mask.shape[1]
        series_features = patch_features.new_zeros(
            (batch_size, series_count, feature_dim)
        )
        patch_weights = patch_features.new_zeros((batch_size, patch_count))

        patch_scores = self.patch_attention(patch_features).squeeze(-1)
        for batch_index in range(batch_size):
            for series_index in range(series_count):
                valid = (
                    patch_mask[batch_index].bool()
                    & (patch_series_index[batch_index] == series_index)
                )
                if not valid.any():
                    continue
                weights = torch.softmax(
                    patch_scores[batch_index, valid], dim=0
                ).to(dtype=patch_features.dtype)
                patch_weights[batch_index, valid] = weights
                series_features[batch_index, series_index] = torch.sum(
                    patch_features[batch_index, valid] * weights.unsqueeze(-1),
                    dim=0,
                )

        valid_series = series_mask.bool()
        empty_studies = ~valid_series.any(dim=1)
        if empty_studies.any():
            raise ValueError("Every study must contain at least one valid series")
        series_scores = self.series_attention(series_features).squeeze(-1)
        mask_value = torch.finfo(series_scores.dtype).min
        series_scores = series_scores.masked_fill(~valid_series, mask_value)
        series_weights = torch.softmax(series_scores, dim=1).to(
            dtype=series_features.dtype
        )
        study_features = torch.sum(
            series_features * series_weights.unsqueeze(-1), dim=1
        )
        return study_features, {
            "patch_attention": patch_weights,
            "series_attention": series_weights,
            "series_features": series_features,
        }
