import torch
import torch.nn as nn

class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

class SASRec(nn.Module):
    def __init__(self, num_items, maxlen=50, hidden_units=50, num_blocks=2, num_heads=1, dropout_rate=0.2):
        super(SASRec, self).__init__()
        self.num_items = num_items
        self.maxlen = maxlen
        self.hidden_units = hidden_units
        
        # We add 1 to num_items because 0 is reserved for padding
        self.item_emb = nn.Embedding(num_items + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)
        
        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        for _ in range(num_blocks):
            new_attn_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = nn.MultiheadAttention(
                embed_dim=hidden_units,
                num_heads=num_heads,
                dropout=dropout_rate,
                batch_first=True
            )
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(hidden_units, dropout_rate)
            self.forward_layers.append(new_fwd_layer)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for embeddings to prevent NaN during early training."""
        nn.init.xavier_uniform_(self.item_emb.weight[1:])  # skip padding idx 0
        nn.init.xavier_uniform_(self.pos_emb.weight)
            
    def forward(self, log_seqs):
        # log_seqs: (batch_size, maxlen)
        seqs = self.item_emb(log_seqs)   # padding_idx=0 already zeroes pad embeddings

        positions = torch.arange(log_seqs.shape[1], dtype=torch.long, device=log_seqs.device)
        positions = positions.unsqueeze(0).expand_as(log_seqs)
        seqs += self.pos_emb(positions)
        seqs = self.emb_dropout(seqs)

        # Zero out padding positions so they don't pollute attention values.
        # Broadcast: (B, L, 1) where pad positions are 0
        pad_mask = (log_seqs != 0).unsqueeze(-1).float()  # (B, L, 1)
        seqs = seqs * pad_mask

        # Causal (future-blinding) mask — purely additive float mask.
        # Shape (L, L): 0 on and below diagonal, -inf above diagonal.
        seq_len = log_seqs.size(1)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), device=log_seqs.device),
            diagonal=1
        )

        for i in range(len(self.attention_layers)):
            seqs = self.attention_layernorms[i](seqs)

            mha_outputs, _ = self.attention_layers[i](
                query=seqs, key=seqs, value=seqs,
                attn_mask=causal_mask            # no key_padding_mask to avoid all-inf rows
            )
            seqs = mha_outputs + seqs

            # Re-zero padding positions after each attention block
            seqs = seqs * pad_mask

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs = seqs * pad_mask

        return seqs

    def predict(self, log_seqs, pos_items, neg_items):
        # seq_emb: (batch_size, maxlen, hidden_units)
        seq_emb = self.forward(log_seqs)
        
        # item embeddings
        pos_emb = self.item_emb(pos_items) # (batch_size, maxlen, hidden_units)
        neg_emb = self.item_emb(neg_items) # (batch_size, maxlen, hidden_units)
        
        # Dot product
        pos_logits = (seq_emb * pos_emb).sum(dim=-1) # (batch_size, maxlen)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1) # (batch_size, maxlen)
        
        return pos_logits, neg_logits
