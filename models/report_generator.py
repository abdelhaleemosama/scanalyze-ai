"""Findings-only opinion candidate generator."""

import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.dropout(values + self.pe[:, : values.size(1)])


class OpinionCandidateGenerator(nn.Module):
    """
    Generate opinion candidates from findings text only.

    The public API intentionally has no image, patch, radiomics, study, series,
    or diagnosis arguments. This makes the Upgrade 5 information boundary
    enforceable by construction.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_length: int = 512,
        pad_token_id: int = 0,
        bos_token_id: int = 101,
        eos_token_id: int = 102,
        diversity_penalty: float = 0.3,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.diversity_penalty = float(diversity_penalty)
        if self.diversity_penalty < 0:
            raise ValueError("Diversity penalty must be non-negative")

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoding = PositionalEncoding(d_model, max_length, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.findings_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.opinion_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers,
        )
        self.output_proj = nn.Linear(d_model, vocab_size)
        self._init_weights()

        logger.info(
            "Findings-only ReportGenerator: d_model=%s, encoder_layers=%s, "
            "decoder_layers=%s, vocab=%s",
            d_model,
            num_encoder_layers,
            num_decoder_layers,
            vocab_size,
        )

    def _init_weights(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(size, size, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def encode_findings(
        self,
        findings_ids: torch.Tensor,
        findings_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode only the supplied findings tokens."""
        embeddings = self.token_embedding(findings_ids) * math.sqrt(self.d_model)
        embeddings = self.pos_encoding(embeddings)
        padding_mask = findings_mask == 0 if findings_mask is not None else None
        memory = self.findings_encoder(
            embeddings,
            src_key_padding_mask=padding_mask,
        )
        return memory, padding_mask

    def forward(
        self,
        findings_ids: torch.Tensor,
        target_ids: torch.Tensor,
        findings_mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced opinion generation from findings tokens."""
        memory, memory_padding_mask = self.encode_findings(findings_ids, findings_mask)
        target_embeddings = self.token_embedding(target_ids) * math.sqrt(self.d_model)
        target_embeddings = self.pos_encoding(target_embeddings)
        target_padding_mask = target_mask == 0 if target_mask is not None else None

        output = self.opinion_decoder(
            tgt=target_embeddings,
            memory=memory,
            tgt_mask=self._causal_mask(target_ids.size(1), target_ids.device),
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.output_proj(output)

    @torch.no_grad()
    def generate_candidates(
        self,
        findings_ids: torch.Tensor,
        findings_mask: Optional[torch.Tensor] = None,
        max_length: Optional[int] = None,
        candidate_count: int = 8,
        num_beams: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate more than four deterministic candidates per findings input.

        Returns token IDs shaped ``[batch, candidate, length]`` and independent
        average log-probability scores shaped ``[batch, candidate]``.
        """
        if candidate_count <= 4:
            raise ValueError("Upgrade 5 requires generation of more than four candidates")
        max_length = max_length or self.max_length
        beam_width = max(candidate_count, num_beams or candidate_count)
        memory, memory_padding_mask = self.encode_findings(findings_ids, findings_mask)
        return self._beam_candidates(
            memory,
            memory_padding_mask,
            max_length,
            beam_width,
            candidate_count,
        )

    @torch.no_grad()
    def generate(
        self,
        findings_ids: torch.Tensor,
        findings_mask: Optional[torch.Tensor] = None,
        max_length: Optional[int] = None,
        num_beams: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compatibility helper returning the highest-scored findings-only candidate."""
        candidates, scores = self.generate_candidates(
            findings_ids,
            findings_mask=findings_mask,
            max_length=max_length,
            candidate_count=max(5, num_beams),
            num_beams=max(5, num_beams),
        )
        return candidates[:, 0], scores[:, 0]

    def _beam_candidates(
        self,
        memory: torch.Tensor,
        memory_padding_mask: Optional[torch.Tensor],
        max_length: int,
        beam_width: int,
        candidate_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = memory.device
        batch_candidates = []
        batch_scores = []

        for batch_index in range(memory.size(0)):
            beams = torch.full(
                (1, 1),
                self.bos_token_id,
                dtype=torch.long,
                device=device,
            )
            beam_scores = torch.zeros(1, device=device)
            finished = torch.zeros(1, dtype=torch.bool, device=device)
            token_counts = torch.zeros(1, device=device)

            for _ in range(max_length - 1):
                beam_count = beams.size(0)
                item_memory = memory[batch_index : batch_index + 1].expand(
                    beam_count, -1, -1
                )
                item_padding_mask = None
                if memory_padding_mask is not None:
                    item_padding_mask = memory_padding_mask[
                        batch_index : batch_index + 1
                    ].expand(beam_count, -1)

                target_embeddings = self.token_embedding(beams) * math.sqrt(self.d_model)
                target_embeddings = self.pos_encoding(target_embeddings)
                output = self.opinion_decoder(
                    tgt=target_embeddings,
                    memory=item_memory,
                    tgt_mask=self._causal_mask(beams.size(1), device),
                    memory_key_padding_mask=item_padding_mask,
                )
                log_probs = F.log_softmax(self.output_proj(output[:, -1]), dim=-1)

                if finished.any():
                    log_probs[finished] = float("-inf")
                    log_probs[finished, self.eos_token_id] = 0.0

                next_scores = beam_scores.unsqueeze(1) + log_probs
                keep = min(beam_width, next_scores.numel())
                top_scores, top_indices = self._select_diverse_expansions(
                    next_scores,
                    keep,
                )
                vocab_size = log_probs.size(-1)
                parent_indices = top_indices // vocab_size
                token_indices = top_indices % vocab_size

                beams = torch.cat(
                    [beams[parent_indices], token_indices.unsqueeze(1)],
                    dim=1,
                )
                token_counts = token_counts[parent_indices] + (~finished[parent_indices]).float()
                finished = finished[parent_indices] | (token_indices == self.eos_token_id)
                beam_scores = top_scores
                if finished.all():
                    break

            normalized_scores = beam_scores / token_counts.clamp_min(1.0)
            order = torch.argsort(normalized_scores, descending=True)[:candidate_count]
            batch_candidates.append(beams[order])
            batch_scores.append(normalized_scores[order])

        max_candidate_count = max(item.size(0) for item in batch_candidates)
        max_sequence_length = max(item.size(1) for item in batch_candidates)
        generated = torch.full(
            (memory.size(0), max_candidate_count, max_sequence_length),
            self.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        scores = torch.full(
            (memory.size(0), max_candidate_count),
            float("-inf"),
            device=device,
        )
        for batch_index, (candidates, item_scores) in enumerate(
            zip(batch_candidates, batch_scores)
        ):
            generated[
                batch_index, : candidates.size(0), : candidates.size(1)
            ] = candidates
            scores[batch_index, : item_scores.size(0)] = item_scores
        return generated, scores

    def _select_diverse_expansions(
        self,
        next_scores: torch.Tensor,
        keep: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select high-scoring expansions while penalizing repeated next tokens."""
        working_scores = next_scores.clone()
        vocab_size = next_scores.size(1)
        selected_scores = []
        selected_indices = []
        for _ in range(keep):
            flat_index = torch.argmax(working_scores.reshape(-1))
            parent_index = flat_index // vocab_size
            token_index = flat_index % vocab_size
            selected_indices.append(flat_index)
            selected_scores.append(next_scores[parent_index, token_index])
            working_scores[parent_index, token_index] = float("-inf")
            working_scores[:, token_index] -= self.diversity_penalty
        return torch.stack(selected_scores), torch.stack(selected_indices)


# Compatibility alias for callers that have not yet renamed the component.
ReportGenerator = OpinionCandidateGenerator
