"""Evidence-first Kvasir-SEG fallback screening and optional frozen-weight evaluation."""
import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import json
import os
import sys
import uuid
from zipfile import ZipFile

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from campaign import HIST, build, evaluate, sha, torch, transform

D=ROOT/"08_external_validation/kvasir_seg"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rgb(data):
    bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def signature(data,image):
    gray=cv2.cvtColor(cv2.resize(image,(512,512),interpolation=cv2.INTER_LINEAR),cv2.COLOR_RGB2GRAY)
    tiny=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    dhash=tiny[:,1:]>tiny[:,:-1]
    return digest(data),digest(str(image.shape).encode()+image.tobytes()),dhash.ravel()


def write(path,fieldnames,data):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader();writer.writerows(data)


def screen(archive):
    original=rows(ROOT/"manifests/RUNTIME_DATASET_INVENTORY.csv")
    assert len(original)==len({r["frame"] for r in original})==612
    cvc=[]
    for record in original:
        data=Path(record["image"]).read_bytes()
        assert digest(data)==record["image_sha256"]
        cvc.append(signature(data,rgb(data)))
    signatures=np.stack([r[2] for r in cvc])
    with ZipFile(archive) as f:
        pairs={key:{} for key in ("images","masks")}
        for filename in f.namelist():
            member=PurePosixPath(filename)
            if member.parent.name in pairs and member.suffix.lower() in (".jpg",".jpeg"):
                collection=pairs[member.parent.name]
                assert member.stem not in collection
                collection[member.stem]=filename
        assert pairs["images"].keys()==pairs["masks"].keys() and len(pairs["images"])==1000
        inventory,candidates=[],[]
        for identity,im in sorted(pairs["images"].items()):
            mask=pairs["masks"][identity]
            data,target=f.read(im),f.read(mask)
            x=rgb(data)
            ref=cv2.imdecode(np.frombuffer(target,np.uint8),cv2.IMREAD_GRAYSCALE)
            assert x.shape[:2]==ref.shape and (ref>127).any()
            raw,pixel,dh=signature(data,x)
            inventory.append(dict(image_id=identity,image_member=im,mask_member=mask,
                                  width=x.shape[1],height=x.shape[0],image_sha256=raw,mask_sha256=digest(target),
                                  foreground_pixels=int((ref>127).sum())))
            distances=np.count_nonzero(signatures!=dh,axis=1)
            for i,(cvc_bytes,cvc_pixels,_) in enumerate(cvc):
                if distances[i]<=6 or raw==cvc_bytes or pixel==cvc_pixels:
                    candidates.append(dict(image_id=identity,cvc_frame=original[i]["frame"],
                                           raw_exact=raw==cvc_bytes,decoded_exact=pixel==cvc_pixels,
                                           dhash_distance=int(distances[i])))
    write(D/"INVENTORY.csv",list(inventory[0]),inventory)
    write(D/"CVC_OVERLAP_CANDIDATES.csv",["image_id","cvc_frame","raw_exact","decoded_exact","dhash_distance"],
          candidates)
    print(json.dumps(dict(archive_sha256=sha(archive),pairs=len(inventory),candidates=len(candidates)),indent=2))


def evaluated_sample(f,row,normalize):
    data=f.read(row["image_member"])
    masks=f.read(row["mask_member"])
    assert digest(data)==row["image_sha256"] and digest(masks)==row["mask_sha256"]
    image=rgb(data)
    mask=cv2.imdecode(np.frombuffer(masks,np.uint8),cv2.IMREAD_GRAYSCALE)>127
    item=normalize(image=image,mask=mask.astype(np.uint8))
    return torch.from_numpy(item["image"]).permute(2,0,1)[None],item["mask"]>0


def predict(archive,frozen):
    torch.set_num_threads(2)
    selected=rows(frozen)
    selected_id={r["image_id"] for r in selected}
    seen_candidates=rows(D/"CVC_OVERLAP_CANDIDATES.csv")
    decisions={(r["image_id"],r["cvc_frame"]):r for r in rows(D/"CVC_OVERLAP_DECISIONS.csv")}
    assert all((r["image_id"],r["cvc_frame"]) in decisions for r in seen_candidates)
    assert not any(r["image_id"] in selected_id and r["decision"]=="exclude" for r in decisions.values())
    assert sha(frozen)==(D/"FROZEN_INVENTORY.sha256").read_text().split()[0]
    schedule=rows(ROOT/"manifests/EXPERIMENT_PRIORITY_REGISTER.csv")
    jobs=[]
    for r in schedule:
        path=runs_root/r["run_id"]
        if not (path/"completion.json").is_file():
            raise FileNotFoundError(f"Missing completed run: {path}")
        reg=json.loads((path/"completion.json").read_text())
        checkpoint=path/reg["checkpoint"]
        assert sha(checkpoint)==reg["checkpoint_sha256"]
        jobs.append(dict(run_id=r["run_id"],architecture=r["architecture"],checkpoint=str(checkpoint),
                         sha256=reg["checkpoint_sha256"]))
    dest.mkdir(parents=True,exist_ok=True)
    registry=dest/"MODEL_REGISTRY.csv"
    if registry.exists():
        assert rows(registry)==jobs
    else:
        write(registry,list(jobs[0]),jobs)
    with ZipFile(archive) as f, torch.inference_mode():
        processor=transform(False)
        for r in jobs:
            result=dest/(r["run_id"]+".csv")
            if result.exists():
                completed=rows(result)
                assert len(completed)==len(selected_id) and {row["image_id"] for row in completed}==selected_id
                assert all(row["checkpoint_sha256"]==r["sha256"] for row in completed)
                continue
            model=build(r["architecture"],"cpu").eval()
            model.load_state_dict(torch.load(r["checkpoint"],map_location="cpu",weights_only=True),strict=True)
            results=[]
            for frame in selected:
                x,mask=evaluated_sample(f,frame,processor)
                probability=model(x).sigmoid()[0,0].numpy()
                results.append(dict(run_id=r["run_id"],image_id=frame["image_id"],checkpoint_sha256=r["sha256"],
                                    **evaluate(mask,probability>.5)))
            tmp=result.with_suffix("."+uuid.uuid4().hex+".tmp")
            write(tmp,list(results[0]),results)
            os.replace(tmp,result)
            print(r["run_id"],len(results),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--frozen-inventory",type=Path)
    parser.add_argument("--runs-root",type=Path,default=Path("runs"))
    parser.add_argument("--out",type=Path,default=Path("runs/kvasir_external"))
    args=parser.parse_args()
    archive=D/"kvasir-seg.zip"
    cv2.setNumThreads(1)
    if args.frozen_inventory:
        predict(archive,args.frozen_inventory,args.runs_root,args.out)
    else:
        screen(archive)


if __name__=="__main__":
    main()
