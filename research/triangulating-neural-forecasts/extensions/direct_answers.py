"""Matched direct-answer comparison, with fitted probes and simple telemetry controls."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load
from eval import Bootstrap, blend, fit_weights, losses, metric
from text_probe import SIZES

NAMES=("qwen","smol","olmo")

def main():
    root=Path(__file__).resolve().parents[1]
    out=root/"outputs"
    raw={name:np.load(out/f"text_zeroshot_{name}.npz") for name in NAMES}
    probed={name:np.load((out if name=="qwen" else out/name)/"text_predictions.npz") for name in NAMES}
    forecasts={}
    targets={}
    for split in ("cal","test","shift"):
        n=len(raw["qwen"][split])
        batch=load(split,SIZES[split])
        y=batch["future"][:n,-1]
        targets[split]=y
        scores={name:p[split] for name,p in raw.items()}
        scores.update({name+"_probe8192":p[split][:n] for name,p in probed.items()})
        scores["last_reading"]=batch["telemetry"][:n,-1]
        scores["center"]=np.full(y.shape,4.0)
        forecasts[split]=scores
    cal=forecasts["cal"]
    best=min(NAMES,key=lambda k:losses(cal[k],targets["cal"]).mean())
    weights=fit_weights(np.stack([cal[k] for k in NAMES],axis=-1),targets["cal"])
    data={"direct_answer_count":[len(targets[s]) for s in ("cal","test","shift")],
          "calibration_selected_best":best,"weighted_members":list(NAMES),"weights_xy":weights.tolist(),
          "zero_shot":"individual models receive zero examples. The optional blend uses calibration labels.",
          "scores":{},"paired_mse_gain":{}}
    for split,rec in forecasts.items():
        rec["calibrated_blend"]=blend([rec[k] for k in NAMES],weights)
        rec["untrained_mean"]=np.stack([rec[k] for k in NAMES]).mean(axis=0)
        y=targets[split]
        data["scores"][split]={k:metric(v,y) for k,v in rec.items()}
        if split!="cal":
            b=Bootstrap(len(y),63210+(split=="shift"))
            data["paired_mse_gain"][split]={ref+"_minus_"+cand:b.mean(losses(rec[ref],y)-losses(rec[cand],y))
                                             for ref,cand in [(best,"calibrated_blend"),
                                                              ("last_reading","calibrated_blend"),
                                                              ("center","calibrated_blend"),
                                                              ("untrained_mean","calibrated_blend")]}
    (out/"text_direct_comparison.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data["calibration_selected_best"],weights)
    for s in ("test","shift"):
        print(s,{k:round(v["mse"],4) for k,v in data["scores"][s].items()})


if __name__=="__main__":
    main()
