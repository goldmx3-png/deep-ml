# Cell 1
import numpy as np

def bigram_avg_nll(P, words, stoi):
    total = 0.0
    count = 0
    for word in words:
        seq = '.' + word + '.'
        for i in range(len(seq) - 1):
            p = P[stoi[seq[i]], stoi[seq[i + 1]]]
            total += -np.log(p)
            count += 1
    if count == 0:
        return 0.0
    return round(total / count, 4)