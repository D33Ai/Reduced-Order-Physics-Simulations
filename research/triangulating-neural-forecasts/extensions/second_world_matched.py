"""Matched-label ConvLSTM–Qwen comparison and paired visual-pretraining controls."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load
from eval import Bootstrap, blend, fit_weights, losses, metric
from text_probe import predict, ridge_lut, track_ids


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts" / "foundation"
    p = np.load(out / "second_world_predictions.npz",allow_pickle=False)
    train = load("train",256)
    states = np.load(root / "outputs" / "text_hidden.npz",allow_pickle=False)["states"].astype(float)
    states /= np.linalg.norm(states,axis=1,keepdims=True)
    lut = ridge_lut(states@states.T,track_ids(train["telemetry"]),train["future"][:,-1])
    keys = ["pretrained","qwen256","random","last","all"]
    records, scores, targets = {}, {}, {}
    for split,n in (("cal",96),("test",128),("shift",128)):
        b = load(split,n)
        targets[split] = b["future"][:,-1]
        records[split] = dict(zip(keys,[p[split+"_image_readout"],predict(b["telemetry"],lut),
                                        p[split+"_random_rollout"],p[split+"_last_observed"],
                                        p[split+"_all_observed"]]))
    models = [("pair",["pretrained","qwen256"]),("random_pair",["random","qwen256"]),
              ("raw_history_pair",["all","qwen256"])]
    fits={}
    for name, members in models:
        x=np.stack([records["cal"][k] for k in members],axis=-1)
        w=fit_weights(x,targets["cal"])
        for d in records.values():
            d[name]=blend([d[k] for k in members],w)
        fits[name]={"members":members,"weights_xy":w.tolist()}
    strongest=min(["pretrained","qwen256"],key=lambda k: losses(records["cal"][k],targets["cal"]).mean())
    comparisons=[(strongest,"pair"),("random","pretrained"),("last","pretrained"),("all","pretrained"),
                 ("random_pair","pair"),("raw_history_pair","pair")]
    contrasts={}
    for split,forecasts in records.items():
        scores[split]={k:metric(v,targets[split]) for k,v in forecasts.items()}
        if split=="cal":
            continue
        bootstrap=Bootstrap(len(targets[split]),46811+(split=="shift"))
        contrasts[split]={a+"_minus_"+b:bootstrap.mean(losses(forecasts[a],targets[split])-losses(forecasts[b],targets[split]))
                          for a,b in comparisons}
    np.savez_compressed(out/"second_world_matched_predictions.npz",
                        **{s+"_"+k:v for s,d in records.items() for k,v in d.items()})
    result={"readout_training_rows":256,"calibration_rows":96,"heldout_rows_per_split":128,
            "fits":fits,"calibration_best_single":strongest,"metrics":scores,"paired_mse_gain":contrasts}
    (out/"second_world_matched.json").write_text(json.dumps(result,indent=2)+"\n")
    for s in contrasts:
        print(s,{k:round(v["mse"],4) for k,v in scores[s].items()})
        print(contrasts[s])


if __name__ == "__main__":
    main()
