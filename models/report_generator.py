"""Conditioned report generator using Transformer decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import logging
import math

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class ReportGenerator(nn.Module):
    """
    Transformer-based report generator conditioned on image features and diagnosis.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        num_diagnoses: int = 15,  # Pass explicitly from config/registry
        vocab_size: int = 30522,  # BERT vocab size
        d_model: int = 512,
        nhead: int = 8,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_length: int = 512,
        pad_token_id: int = 0,
        bos_token_id: int = 101,
        eos_token_id: int = 102,
    ):
        """
        Initialize the report generator.
        
        Args:
            feature_dim: Image feature dimension
            num_diagnoses: Number of diagnosis classes
            vocab_size: Vocabulary size
            d_model: Model dimension
            nhead: Number of attention heads
            num_decoder_layers: Number of decoder layers
            dim_feedforward: Feed-forward dimension
            dropout: Dropout probability
            max_length: Maximum sequence length
            pad_token_id: Padding token ID
            bos_token_id: Beginning-of-sequence token ID
            eos_token_id: End-of-sequence token ID
        """
        super().__init__()
        
        self.d_model = d_model
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        
        # Condition encoder: project features + diagnosis to model dimension
        self.feature_proj = nn.Linear(feature_dim, d_model)
        self.diagnosis_embedding = nn.Embedding(num_diagnoses, d_model)
        self.condition_norm = nn.LayerNorm(d_model)
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoding = PositionalEncoding(d_model, max_length, dropout)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        # Initialize
        self._init_weights()
        
        logger.info(f"ReportGenerator: d_model={d_model}, layers={num_decoder_layers}, vocab={vocab_size}")
    
    def _init_weights(self):
        """Initialize weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask."""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def encode_condition(
        self,
        features: torch.Tensor,
        diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode the conditioning information.
        
        Args:
            features: (B, feature_dim) image features
            diagnosis: (B,) diagnosis indices
            
        Returns:
            memory: (B, 2, d_model) conditioning sequence
        """
        # Project features
        feat_emb = self.feature_proj(features)  # (B, d_model)
        
        # Get diagnosis embedding
        diag_emb = self.diagnosis_embedding(diagnosis)  # (B, d_model)
        
        # Combine as sequence
        memory = torch.stack([feat_emb, diag_emb], dim=1)  # (B, 2, d_model)
        memory = self.condition_norm(memory)
        
        return memory
    
    def forward(
        self,
        features: torch.Tensor,
        diagnosis: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for training.
        
        Args:
            features: (B, feature_dim) image features
            diagnosis: (B,) diagnosis indices
            target_ids: (B, L) target token IDs (teacher forcing)
            target_mask: (B, L) padding mask (1 for valid, 0 for padding)
            
        Returns:
            logits: (B, L, vocab_size)
        """
        batch_size, seq_len = target_ids.shape
        device = target_ids.device
        
        # Encode conditions
        memory = self.encode_condition(features, diagnosis)
        
        # Embed target tokens
        tgt_emb = self.token_embedding(target_ids) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoding(tgt_emb)
        
        # Create causal mask
        tgt_mask = self._generate_square_subsequent_mask(seq_len, device)
        
        # Create padding mask
        if target_mask is not None:
            tgt_key_padding_mask = (target_mask == 0)
        else:
            tgt_key_padding_mask = None
        
        # Decode
        output = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        
        # Project to vocabulary
        logits = self.output_proj(output)
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        diagnosis: torch.Tensor,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        num_beams: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate report text.
        
        Args:
            features: (B, feature_dim) image features
            diagnosis: (B,) diagnosis indices
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling threshold
            num_beams: Beam search width (1 = greedy/sampling)
            
        Returns:
            generated_ids: (B, L) generated token IDs
            scores: (B,) sequence scores
        """
        if max_length is None:
            max_length = self.max_length
        
        batch_size = features.size(0)
        device = features.device
        
        # Encode conditions
        memory = self.encode_condition(features, diagnosis)
        
        if num_beams > 1:
            return self._beam_search(memory, max_length, num_beams)
        else:
            return self._greedy_or_sample(memory, max_length, temperature, top_k, top_p)
    
    def _greedy_or_sample(
        self,
        memory: torch.Tensor,
        max_length: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Greedy decoding or sampling."""
        batch_size = memory.size(0)
        device = memory.device
        
        # Start with BOS token
        generated = torch.full((batch_size, 1), self.bos_token_id, dtype=torch.long, device=device)
        scores = torch.zeros(batch_size, device=device)
        
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_length - 1):
            # Embed generated tokens
            tgt_emb = self.token_embedding(generated) * math.sqrt(self.d_model)
            tgt_emb = self.pos_encoding(tgt_emb)
            
            # Causal mask
            tgt_mask = self._generate_square_subsequent_mask(generated.size(1), device)
            
            # Decode
            output = self.decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask)
            
            # Get next token logits
            next_logits = self.output_proj(output[:, -1, :])  # (B, vocab)
            
            # Apply temperature
            if temperature != 1.0:
                next_logits = next_logits / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_logits[indices_to_remove] = float('-inf')
            
            # Sample or greedy
            probs = F.softmax(next_logits, dim=-1)
            if temperature > 0:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            
            # Update scores
            token_scores = torch.log(probs.gather(-1, next_token).squeeze(-1) + 1e-10)
            scores = scores + token_scores * (~finished).float()
            
            # Check for EOS
            finished = finished | (next_token.squeeze(-1) == self.eos_token_id)
            
            # Append
            generated = torch.cat([generated, next_token], dim=1)
            
            if finished.all():
                break
        
        return generated, scores
    
    def _beam_search(
        self,
        memory: torch.Tensor,
        max_length: int,
        num_beams: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Simple beam search implementation."""
        batch_size = memory.size(0)
        device = memory.device
        
        # For simplicity, process batch sequentially
        all_generated = []
        all_scores = []
        
        for b in range(batch_size):
            mem = memory[b:b+1].expand(num_beams, -1, -1)
            
            # Initialize beams
            beams = torch.full((num_beams, 1), self.bos_token_id, dtype=torch.long, device=device)
            beam_scores = torch.zeros(num_beams, device=device)
            
            for step in range(max_length - 1):
                # Embed
                tgt_emb = self.token_embedding(beams) * math.sqrt(self.d_model)
                tgt_emb = self.pos_encoding(tgt_emb)
                
                # Decode
                tgt_mask = self._generate_square_subsequent_mask(beams.size(1), device)
                output = self.decoder(tgt=tgt_emb, memory=mem, tgt_mask=tgt_mask)
                
                # Get logits
                logits = self.output_proj(output[:, -1, :])
                log_probs = F.log_softmax(logits, dim=-1)
                
                # Expand scores
                vocab_size = log_probs.size(-1)
                next_scores = beam_scores.unsqueeze(1) + log_probs  # (num_beams, vocab)
                
                # Flatten and get top beams
                next_scores = next_scores.view(-1)
                top_scores, top_indices = torch.topk(next_scores, num_beams)
                
                # Get beam and token indices
                beam_indices = top_indices // vocab_size
                token_indices = top_indices % vocab_size
                
                # Update beams
                beams = torch.cat([beams[beam_indices], token_indices.unsqueeze(1)], dim=1)
                beam_scores = top_scores
                
                # Check for EOS
                if (token_indices == self.eos_token_id).all():
                    break
            
            # Take best beam
            best_idx = beam_scores.argmax()
            all_generated.append(beams[best_idx])
            all_scores.append(beam_scores[best_idx])
        
        # Pad to same length
        max_len = max(g.size(0) for g in all_generated)
        generated = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long, device=device)
        for b, g in enumerate(all_generated):
            generated[b, :g.size(0)] = g
        
        scores = torch.stack(all_scores)
        
        return generated, scores
