"""Matched text representation geometry, with two distinct permutation controls."""
import itertools
import json
from pathlib import Path

import numpy as np


def centered_unit_gram(states):
    x = np.asarray(states, dtype=np.float64)
    x -= x.mean(axis=0)
    gram = x @ x.T
    return gram / np.sqrt(np.sum(gram * gram))


def dot(a,b,index):
    return float(np.einsum('ij,ij->',a,b[np.ix_(index,index)]))


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/"outputs"
    names = ("qwen","smol","olmo")
    grams={}
    for name in names:
        path = (out if name=="qwen" else out/name)/"text_hidden.npz"
        grams[name] = centered_unit_gram(np.load(path,allow_pickle=False)["states"].copy())
    tracks = np.array(list(itertools.product(range(9),repeat=3)))
    grams["positional_onehot"] = centered_unit_gram(np.eye(9)[tracks].reshape(729,27))
    grams["raw_coordinates"] = centered_unit_gram(tracks)
    rng=np.random.default_rng(50221)
    draws=99
    shuffle=[rng.permutation(729) for _ in range(draws)]
    cipher=[]
    for _ in range(draws):
        recoded=np.stack([rng.permutation(9)[tracks[:,j]] for j in range(3)],axis=1)
        cipher.append(recoded@np.array([81,9,1]))
    panels={}
    for first,second in itertools.combinations(grams,2):
        if first not in names:
            continue
        a,b=grams[first],grams[second]
        observed=float(np.einsum("ij,ij->",a,b))
        rec={"linear_CKA":observed}
        for kind,indices in [("random_row",shuffle),("digit_cipher",cipher)]:
            null=np.asarray([dot(a,b,index) for index in indices])
            rec[kind]={"mean":float(np.mean(null)),"q025":float(np.quantile(null,.025)),
                       "q975":float(np.quantile(null,.975)),
                       "upper_tail_mc_p":float((1+np.count_nonzero(null >= observed-1e-12))/(draws+1))}
        panels[first+"__"+second]=rec
    data={"test":"linear centered kernel alignment; Frobenius normalized Gram inner product",
          "stimuli":"all 729 text prompts; uniform over possible inputs, including physically unlikely histories",
          "draws":draws,"seed":50221,"unit":"one complete scalar three-reading prompt",
          "nulls":{"random_row":"permute second representation rows",
                   "digit_cipher":"independent random 0..8 bijection at each of three positions, applied to second representation. Preserves each same-position token equality and destroys ordinal identity."},
          "interpretation":"Shared last-token geometry can reflect common serialization, token identity or numeric priors. The cipher also changes digit identities; neither comparison establishes a mechanism for a physical forecast.",
          "pairs":panels}
    (out/"text_geometry.json").write_text(json.dumps(data,indent=2)+"\n")
    for pair,rec in panels.items():
        print(pair,round(rec["linear_CKA"],3),round(rec["random_row"]["mean"],3),
              round(rec["digit_cipher"]["mean"],3))


if __name__=="__main__":
    main()
