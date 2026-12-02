"""Compare three independent language checkpoints with two visual forecasting checkpoints.

Finite-benchmark validation. Each readout receives the same 256 labeled episodes.
All selection and blending use the 96 dedicated calibration episodes.
"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load
from eval import Bootstrap, blend, fit_weights, losses, metric
from text_probe import predict, ridge_lut, track_ids

TEXT = ("qwen","smol","olmo")
VIDEO = ("vjepa","convlstm")
SIZES = {"train":256,"cal":96,"test":128,"shift":128}


def main():
    root = Path(__file__).resolve().parents[1]
    output = root/"artifacts"/"foundation"
    video = np.load(output/"vjepa_predictions.npz",allow_pickle=False)
    conv = np.load(output/"second_world_predictions.npz",allow_pickle=False)
    batches = {s:load(s,n) for s,n in SIZES.items()}
    train = batches.pop("train")
    train_ids = track_ids(train["telemetry"])
    end = train["future"][:,-1]
    luts={}
    for name in TEXT:
        base = root/"outputs"
        if name != "qwen":
            base = base/name
        # Convert to float64 before normalizing, consistent with the 8192-row probe.
        states = np.load(base/"text_hidden.npz",allow_pickle=False)["states"].astype(np.float64)
        states /= np.linalg.norm(states,axis=1,keepdims=True)
        luts[name] = ridge_lut(states @ states.T, train_ids, end)
    luts["telemetry_lookup"] = ridge_lut(np.eye(729), train_ids, end)
    records,targets={},{}
    for split,b in batches.items():
        records[split] = {name:predict(b["telemetry"],lut) for name,lut in luts.items()}
        records[split].update(vjepa=video[split+"_future_latent"],
                              convlstm=conv[split+"_image_readout"],
                              pixels_ridge=conv[split+"_all_observed"])
        targets[split]=b["future"][:,-1]
    cal=records["cal"]
    fits={}
    def add(name,keys,mode="axis"):
        keys=list(keys)
        preds=np.stack([cal[k] for k in keys],axis=-1)
        weights = (np.full((2,len(keys)),1/len(keys)) if mode=="equal"
                   else fit_weights(preds, targets["cal"], mode=="axis"))
        for rec in records.values():
            rec[name]=blend([rec[k] for k in keys],weights)
        fits[name]={"members":keys,"weights_xy":weights.tolist()}
    add("all_five",TEXT+VIDEO)
    add("all_five_equal",TEXT+VIDEO,"equal")
    add("all_five_scalar",TEXT+VIDEO,"scalar")
    add("all_text",TEXT)
    add("both_video",VIDEO)
    add("simple_control",["telemetry_lookup","pixels_ridge"])
    candidate_pairs=[]
    for lm,vid in itertools.product(TEXT,VIDEO):
        name=f"{lm}__{vid}"
        add(name,[lm,vid])
        candidate_pairs.append(name)
    def best(keys):
        return min(keys,key=lambda k:losses(cal[k],targets["cal"]).mean())
    single=best(TEXT+VIDEO)
    pair=best(candidate_pairs)
    references=dict(best_single=single,best_mixed_pair=pair,text_only="all_text",
                    video_only="both_video",simple_control="simple_control",
                    equal="all_five_equal",scalar="all_five_scalar")
    result={"status":"Exploratory matched-budget cross-check; calibration-selected models held fixed under bootstrap.",
            "models":{"qwen":"Qwen2.5-1.5B-Instruct","smol":"SmolLM2-1.7B-Instruct",
                      "olmo":"OLMo-2-0425-1B-Instruct","vjepa":"V-JEPA 2 ViT-L latent predictor",
                      "convlstm":"Keras Moving MNIST ConvLSTM rollout"},
            "sizes":SIZES,"fits":fits,"references":references,"scores":{},"paired_mse_gain":{}}
    for split,rec in records.items():
        targets_split=targets[split]
        result["scores"][split]={name:metric(p,targets_split) for name,p in rec.items()}
        if split=="cal":
            continue
        boot=Bootstrap(len(targets_split),3151+(split=="shift"))
        base=losses(rec["all_five"],targets_split)
        result["paired_mse_gain"][split]={name:boot.mean(losses(rec[key],targets_split)-base)
                                          for name,key in references.items()}
    np.savez_compressed(output/"five_model_predictions.npz", **{
        split+"_"+name:p for split,rec in records.items() for name,p in rec.items()})
    (output/"five_model_panel.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Calibration-selected models",single,pair)
    for split in ("test","shift"):
        print(split,{key:round(result["scores"][split][key]["mse"],4)
                     for key in list(TEXT+VIDEO)+[pair,"all_five","simple_control"]})
        print(result["paired_mse_gain"][split])


if __name__=="__main__":
    main()
