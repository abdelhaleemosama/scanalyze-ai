"""Tokenizer for radiology reports."""

import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class ReportTokenizer:
    """
    Simple tokenizer for radiology reports.
    Uses word-level tokenization with a medical vocabulary.
    
    For production, consider using transformers.AutoTokenizer with
    a medical model like BioClinicalBERT.
    """
    
    # Special tokens
    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    BOS_TOKEN = "[BOS]"
    EOS_TOKEN = "[EOS]"
    
    def __init__(
        self,
        vocab_path: Optional[str] = None,
        max_vocab_size: int = 30000,
        min_freq: int = 2,
    ):
        """
        Initialize tokenizer.
        
        Args:
            vocab_path: Path to vocabulary file
            max_vocab_size: Maximum vocabulary size
            min_freq: Minimum frequency for vocab inclusion
        """
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        
        # Initialize special tokens
        self.special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        
        self.token_to_id = {token: i for i, token in enumerate(self.special_tokens)}
        self.id_to_token = {i: token for i, token in enumerate(self.special_tokens)}
        
        self.pad_token_id = self.token_to_id[self.PAD_TOKEN]
        self.unk_token_id = self.token_to_id[self.UNK_TOKEN]
        self.bos_token_id = self.token_to_id[self.BOS_TOKEN]
        self.eos_token_id = self.token_to_id[self.EOS_TOKEN]
        
        self.vocab_size = len(self.special_tokens)
        
        # Load vocab if provided
        if vocab_path:
            self.load_vocab(vocab_path)
    
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from texts."""
        word_freq = {}
        
        for text in texts:
            tokens = self._tokenize(text)
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_freq.items(), key=lambda x: -x[1])
        
        # Add words to vocabulary
        for word, freq in sorted_words:
            if freq < self.min_freq:
                break
            if len(self.token_to_id) >= self.max_vocab_size:
                break
            if word not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[word] = idx
                self.id_to_token[idx] = word
        
        self.vocab_size = len(self.token_to_id)
        logger.info(f"Built vocabulary with {self.vocab_size} tokens")
    
    def save_vocab(self, path: str):
        """Save vocabulary to file."""
        with open(path, 'w') as f:
            for token, idx in sorted(self.token_to_id.items(), key=lambda x: x[1]):
                f.write(f"{token}\t{idx}\n")
    
    def load_vocab(self, path: str):
        """Load vocabulary from file."""
        self.token_to_id = {}
        self.id_to_token = {}
        
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    token, idx = parts
                    idx = int(idx)
                    self.token_to_id[token] = idx
                    self.id_to_token[idx] = token
        
        self.vocab_size = len(self.token_to_id)
        
        # Update special token IDs
        self.pad_token_id = self.token_to_id.get(self.PAD_TOKEN, 0)
        self.unk_token_id = self.token_to_id.get(self.UNK_TOKEN, 1)
        self.bos_token_id = self.token_to_id.get(self.BOS_TOKEN, 2)
        self.eos_token_id = self.token_to_id.get(self.EOS_TOKEN, 3)
        
        logger.info(f"Loaded vocabulary with {self.vocab_size} tokens")
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        # Simple preprocessing
        text = text.lower()
        
        # Replace common punctuation with spaces
        for char in '.,;:!?()[]{}"\'-':
            text = text.replace(char, ' ')
        
        # Split and filter
        tokens = text.split()
        tokens = [t for t in tokens if t]
        
        return tokens
    
    def encode(
        self,
        text: str,
        max_length: int = 512,
        add_special_tokens: bool = True,
        padding: str = 'max_length',
        truncation: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            add_special_tokens: Add BOS/EOS tokens
            padding: 'max_length' or 'none'
            truncation: Truncate to max_length
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        tokens = self._tokenize(text)
        
        # Convert to IDs
        ids = [self.token_to_id.get(t, self.unk_token_id) for t in tokens]
        
        # Add special tokens
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        
        # Truncate
        if truncation and len(ids) > max_length:
            ids = ids[:max_length - 1] + [self.eos_token_id]
        
        # Create attention mask
        attention_mask = [1] * len(ids)
        
        # Pad
        if padding == 'max_length':
            pad_len = max_length - len(ids)
            ids = ids + [self.pad_token_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len
        
        return {
            'input_ids': np.array(ids, dtype=np.int64),
            'attention_mask': np.array(attention_mask, dtype=np.int64),
        }
    
    def decode(
        self,
        ids: np.ndarray,
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs to text.
        
        Args:
            ids: Token IDs
            skip_special_tokens: Skip special tokens in output
            
        Returns:
            Decoded text
        """
        if isinstance(ids, (list, np.ndarray)):
            ids = list(ids)
        
        tokens = []
        for idx in ids:
            token = self.id_to_token.get(idx, self.UNK_TOKEN)
            
            if skip_special_tokens and token in self.special_tokens:
                if token == self.EOS_TOKEN:
                    break
                continue
            
            tokens.append(token)
        
        return ' '.join(tokens)
    
    def batch_encode(
        self,
        texts: List[str],
        max_length: int = 512,
    ) -> Dict[str, np.ndarray]:
        """Encode a batch of texts."""
        all_ids = []
        all_masks = []
        
        for text in texts:
            encoding = self.encode(text, max_length=max_length)
            all_ids.append(encoding['input_ids'])
            all_masks.append(encoding['attention_mask'])
        
        return {
            'input_ids': np.stack(all_ids),
            'attention_mask': np.stack(all_masks),
        }
    
    def batch_decode(
        self,
        ids_batch: np.ndarray,
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode a batch of token IDs."""
        return [self.decode(ids, skip_special_tokens) for ids in ids_batch]


def get_tokenizer(config, vocab_path: Optional[str] = None):
    """
    Get tokenizer based on configuration.
    
    For production, use HuggingFace tokenizer:
    ```python
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    ```
    """
    if vocab_path:
        tokenizer = ReportTokenizer(vocab_path=vocab_path)
    else:
        tokenizer = ReportTokenizer()
    
    return tokenizer
