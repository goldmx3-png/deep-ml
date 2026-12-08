# Cell 1
import numpy as np

def learned_positional_encoding(token_embeddings, position_embedding_table, start_pos=0):
    x = np.asarray(token_embeddings, dtype=float)
    table = np.asarray(position_embedding_table, dtype=float)
    seq_len = x.shape[1]
    pos = table[start_pos:start_pos + seq_len]   # (seq_len, d_model)
    return x + pos                                # broadcasts over the batch