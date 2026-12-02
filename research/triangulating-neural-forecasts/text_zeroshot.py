"""Direct answer benchmark with two externally pretrained instruction LMs."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from data import load
from text_probe import CHECKPOINTS, SIZES

PROMPT = (
    "<|im_start|>user\nA puck moves on integer positions 0 to 8. Its speed is one cell per step. "
    "When it reaches a wall at 0 or 8 it reverses direction. Here are noisy position readings at times "
    "0, 1, 2. Estimate its true position at time 5, three steps after the last reading. "
    "Reply with only one digit. Readings: {a}, {b}, {c}.<|im_end|>\n<|im_start|>assistant\n"
)


def evaluate(args):
    prompt_format = PROMPT
    if args.name == "olmo":
        prompt_format = PROMPT.replace("<|im_start|>user", "<|user|>").replace("<|im_end|>\n<|im_start|>assistant", "\n<|assistant|>")
    n = args.count
    repo, revision, _, expected, _ = CHECKPOINTS[args.name]
    with open(args.model, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected checkpoint digest {digest}")
    batches = {s:{k:v[:n] for k,v in load(s,size).items()}
               for s,size in SIZES.items() if s != "train"}
    tables = {s:batch["telemetry"].transpose(0,2,1) for s,batch in batches.items()}
    tracks = sorted({tuple(ts.tolist()) for arr in tables.values() for ts in arr.reshape(-1,3)})
    url = f"http://127.0.0.1:{args.port}"
    def query(track):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        a,b,c=track
        payload = {"prompt":prompt_format.format(a=a,b=b,c=c), "n_predict":1,
                   "temperature":0, "seed":1, "grammar":"root ::= [0-8]",
                   "cache_prompt":True}
        req = urllib.request.Request(url+"/completion", data=json.dumps(payload).encode(),
                                     headers={"Content-Type":"application/json"})
        with opener.open(req,timeout=180) as response:
            answer=json.load(response)
        raw=answer["content"]
        if not re.fullmatch("[0-8]",raw):
            raise ValueError(f"Invalid response {raw!r}")
        return dict(track=track, raw=raw, value=int(raw))
    args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile() as log:
        command=[args.server,"-m",args.model,"--host","127.0.0.1","--port",str(args.port),
                 "-ngl","0","-t",str(args.threads),"-tb",str(args.threads),"-c","2048",
                 "-np","1","-b","256","-ub","256","--no-warmup"]
        proc=subprocess.Popen(command,stdout=log,stderr=log)
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-2000:])
                try:
                    with opener.open(url+"/health",timeout=3) as response:
                        if response.status==200:
                            break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError("Generation server failed to become healthy")
            answers=[]
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for answer in pool.map(query,tracks):
                    answers.append(answer)
                    if len(answers)%50==0:
                        print(f"{args.name}: answered {len(answers)} of {len(tracks)}",flush=True)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace")[-4000:],flush=True)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    lookup={tuple(row["track"]):row["value"] for row in answers}
    predictions={}
    metrics={}
    for split,arr in tables.items():
        pred=np.asarray([lookup[tuple(ts)] for ts in arr.reshape(-1,3)],np.int64).reshape(-1,2)
        predictions[split]=pred
        err=pred-batches[split]["future"][:,-1]
        metrics[split]={"mean_distance":float(np.linalg.norm(err,axis=1).mean()),
                        "rmse_all":float(np.sqrt(np.mean(err**2)))}
    build = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=True)
    report=dict(checkpoint=repo,revision=revision,sha256=digest,quantization="Q4_K_M",
                llama_cpp=(build.stdout+build.stderr).strip(),prompt=prompt_format,temperature=0,
                grammar="root ::= [0-8]", max_new_tokens=1, seed=1,threads=args.threads,
                arms="Each scalar telemetry history prompted independently; no fitting.",
                episodes_per_split=n,selection="first n of canonical full-size split",
                counts_by_split={s:len(y) for s,y in predictions.items()},
                unique_axis_histories=len(answers),scores=metrics,outputs=answers)
    filename=f"text_zeroshot_{args.name}"
    (args.output/(filename+".json")).write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(args.output/(filename+".npz"),**predictions)
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",required=True,choices=list(CHECKPOINTS))
    parser.add_argument("--model",required=True)
    parser.add_argument("--server",default="llama-server")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--port",type=int,default=18045)
    parser.add_argument("--count",type=int,default=128)
    parser.add_argument("--output",type=Path,default=Path("outputs"))
    evaluate(parser.parse_args())
