import torch
import pytest
from src.models.sasrec import SASRec

def test_sasrec_forward_shape(num_items):
    """Test that SASRec forward pass returns correct output shape."""
    model = SASRec(num_items=num_items, maxlen=50, hidden_units=16)
    # Batch of 4 sequences of length 50
    log_seqs = torch.randint(1, num_items + 1, (4, 50))
    
    output = model(log_seqs)
    
    assert output.shape == (4, 50, 16)

def test_sasrec_predict_shape(num_items):
    """Test that SASRec predict method returns correct logit shapes."""
    model = SASRec(num_items=num_items, maxlen=50, hidden_units=16)
    log_seqs = torch.randint(1, num_items + 1, (4, 50))
    pos_items = torch.randint(1, num_items + 1, (4, 50))
    neg_items = torch.randint(1, num_items + 1, (4, 50))
    
    pos_logits, neg_logits = model.predict(log_seqs, pos_items, neg_items)
    
    assert pos_logits.shape == (4, 50)
    assert neg_logits.shape == (4, 50)

def test_sasrec_padding_handling(num_items):
    """Test that SASRec handles padding (0) correctly by not producing NaNs."""
    model = SASRec(num_items=num_items, maxlen=50, hidden_units=16)
    # Sequence with lot of padding
    log_seqs = torch.zeros((2, 50), dtype=torch.long)
    log_seqs[:, -5:] = torch.randint(1, num_items + 1, (2, 5))
    
    output = model(log_seqs)
    
    assert not torch.isnan(output).any()
    # Check if padding positions (where log_seqs == 0) result in zero embeddings in output due to our pad_mask
    mask = (log_seqs == 0).unsqueeze(-1).expand_as(output)
    # Since we multiply by pad_mask at the end of forward, they should be exactly 0
    assert (output[mask] == 0).all()
