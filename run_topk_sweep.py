#!/usr/bin/env python3
"""Evaluate QiYao-M across frozen Time-MMD final TopK settings."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
MODES = {"endogenous": ("endogenous",), "exogenous": ("exogenous",), "both": ("endogenous", "exogenous")}
TARGET = {
    "Agriculture": {"endogenous": (.199443851064,.288383086757), "exogenous": (.173518616827,.283933062546)},
    "Climate": {"endogenous": (.827928186607,.724565136168), "exogenous": (.827138982011,.722722647989)},
    "SocialGood": {"endogenous": (.759765585729,.295548747509), "exogenous": (.722346395296,.293087466719)},
    "Energy": {"endogenous": (.236821461293,.337586192506), "exogenous": (.210902471686,.324868898897)},
}
TOPKS = (4,8,12,16,20,24,28)
PROFILES = ("expanded","original")


def load_json(path):
    return json.loads(path.read_text())


def data_manifest(root):
    meta=load_json(root/"manifest.json")
    if meta.get("protocol")!="qiyaom_timemmd_final_topk_v1":
        raise ValueError("Unexpected data manifest")
    for source, spec in meta["sources"].items():
        if set(spec["profiles"])!=set(PROFILES):
            raise ValueError(f"{source}: unexpected retrieval profiles")
    return meta


def verify_data(root, manifest, selected):
    for rel, expected in manifest["sha256"].items():
        if Path(rel).parts[1] not in selected:
            continue
        sha=hashlib.sha256()
        with (root/rel).open("rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                sha.update(block)
        if sha.hexdigest() != expected:
            raise ValueError(f"File hash mismatch: {rel}")
    print("Data SHA-256 OK:", ", ".join(selected), flush=True)


def positive(s):
    n=int(s)
    if n<1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def resolve_device(requested, npu_id=None):
    """Resolve --device into a concrete torch device: NPU, then CUDA, then CPU.

    Accepts bare types ('auto','npu','cuda','cpu') plus indexed forms
    ('npu:1','cuda:0'). 'auto' prefers Ascend NPU when torch_npu is importable,
    then CUDA, then CPU; an explicit npu/cuda request fails loudly rather than
    silently degrading to CPU.
    """
    import torch
    kind,_,idx=requested.partition(":")
    index=int(idx) if idx else npu_id
    if kind in ("auto","npu"):
        try:
            import torch_npu  # noqa: F401  (registers the 'npu' backend)
            npu=torch_npu.npu
        except ImportError:
            npu=None
        if npu is not None and npu.is_available():
            target=0 if index is None else index
            if target>=npu.device_count():
                raise RuntimeError(f"NPU index {target} but only {npu.device_count()} visible")
            npu.set_device(torch.device("npu",target))
            return torch.device("npu",target)
        if kind=="npu":
            raise RuntimeError("NPU requested but torch_npu unavailable; pass --device cpu/cuda")
    if kind in ("auto","cuda"):
        if torch.cuda.is_available():
            count=torch.cuda.device_count()
            return torch.device("cuda",0 if index is None else min(index,count-1))
        if kind=="cuda":
            raise RuntimeError("CUDA requested but unavailable; pass --device cpu")
    return torch.device("cpu")


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, default="both")
    p.add_argument("--internal-checkpoint", type=Path, help="Endogenous checkpoint directory")
    p.add_argument("--external-checkpoint", type=Path, help="v11 checkpoint with relation weights and shared head")
    p.add_argument("--shared-head", type=Path, help="Optional explicit shared_head_state.pt (also works for endogenous-only)")
    p.add_argument("--data-dir", type=Path, default=ROOT/"data")
    p.add_argument("--output-dir", type=Path, default=Path("results_topk_sweep"))
    p.add_argument("--dataset", choices=tuple(TARGET)+("all",), default="all")
    p.add_argument("--device", default="auto",
                   help="auto (NPU > CUDA > CPU), npu, cuda, or cpu (default: auto)")
    p.add_argument("--npu-id", type=int, default=None,
                   help="Accelerator index for NPU/CUDA; default 0")
    p.add_argument("--batch-size", type=positive, help="Default: 8")
    p.add_argument("--topk", type=int, choices=TOPKS, nargs="+",
                   help="Run selected final K values only, e.g. --topk 4 16 28")
    p.add_argument("--profile", choices=PROFILES, default="expanded",
                   help="expanded: 28 candidates per modality; original: reuse previous per-modality caps")
    p.add_argument("--endo-history", type=positive, default=256,
                   help="Endogenous-only history cap in points for --endo-short-datasets (default: 256)")
    p.add_argument("--endo-short-datasets", choices=tuple(TARGET), nargs="+", default=["SocialGood","Climate"],
                   help="Datasets whose endogenous baseline is fed a recent-history-only window "
                        "(default: SocialGood Climate); exogenous always keeps full history")
    p.add_argument("--endo-full-history", action="store_true",
                   help="Disable --endo-history and restore the full-history endogenous baseline")
    p.add_argument("--limit-queries", type=positive, help="Smoke-test the first N queries per dataset; never a full score")
    p.add_argument("--verify-data", action="store_true", help="Verify all selected input file hashes before inference")
    p.add_argument("--check-data", action="store_true", help="Only verify the inputs; no model required")
    a=p.parse_args()
    if not a.check_data:
        if not a.internal_checkpoint:
            p.error("--internal-checkpoint is required for inference")
        if a.mode != "endogenous" and not a.external_checkpoint:
            p.error("--external-checkpoint is required for exogenous and both")
        if not (a.external_checkpoint or a.shared_head):
            p.error("pass --external-checkpoint or --shared-head even in endogenous mode to preserve the Table 1 head")
    return a


def check_indices(name, spec, rows, future, fm, avail, packed):
    import numpy as np

    for profile in PROFILES:
        ids,sim=packed[profile+"_ids"],packed[profile+"_sim"]
        if ids.shape!=(len(rows),max(TOPKS)) or sim.shape!=(*ids.shape,2):
            raise ValueError(f"{name}/{profile}: malformed sweep arrays")
        if np.any(ids < -1) or np.any(ids >= len(future)) or not np.isfinite(sim).all() or (np.abs(sim)>1).any():
            raise ValueError(f"{name}/{profile}: invalid candidate IDs or similarities")
        keep=ids>=0
        if np.any(keep[:,1:]&~keep[:,:-1]) or not keep.any(-1).all():
            raise ValueError(f"{name}/{profile}: invalid candidate padding or empty retrieval")
        if profile=="expanded" and not keep.all():
            raise ValueError(f"{name}: expanded list does not cover the entire TopK sweep")
        for i,row in enumerate(rows):
            cand=ids[i,keep[i]]
            h=row["horizon"]
            if len(np.unique(cand))!=len(cand) or not ((avail[cand]>=h)&fm[cand,:h].any(-1)).all():
                raise ValueError(f"{name}/{profile}: duplicate or ineligible candidate")
            if profile=="original":
                k=min(16,len(cand))
                if not np.array_equal(cand[:k],row["candidate_ids"]) or not np.array_equal(
                        sim[i,:k],np.asarray(row["similarity"],np.float32)):
                    raise ValueError(f"{name}: frozen original Top16 differs from the previous handoff")


def launch(a, selected, manifest):
    import numpy as np
    import torch
    import zarr
    from qiyaom import EndoMultimodalPredictor, ExoMultimodalRetrievalEnhancer

    torch.set_num_threads(2)
    # TF32 / cudnn flags exist only on CUDA builds; guard so torch_npu builds work.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    device=resolve_device(a.device,a.npu_id)
    print(f"Device: {device}",flush=True)
    def tensor(x):
        return torch.from_numpy(x).to(device)
    def load_state(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    head=a.shared_head if a.shared_head else a.external_checkpoint/"shared_head_state.pt"
    endo=EndoMultimodalPredictor.from_pretrained(a.internal_checkpoint,map_location="cpu").float().to(device).eval()
    endo.base_model.output_head.load_state_dict(load_state(head),strict=True)
    if endo.patch_size != 32:
        raise ValueError("Frozen Time-MMD inputs require a 32-point patch")
    modes=MODES[a.mode]
    exo=None
    if "exogenous" in modes:
        cfg=a.external_checkpoint/"external_rag_config.json"
        cfg=load_json(cfg) if cfg.is_file() else {}
        if cfg.get("training_version",11)!=11:
            raise ValueError("This package expects the v11 relation-K/null-K checkpoint")
        exo=ExoMultimodalRetrievalEnhancer(endo.d_model,heads=int(cfg.get("num_heads",16)),
                                         num_layers=int(cfg.get("num_layers",5)))
        exo.load_state_dict(load_state(a.external_checkpoint/"external_rag_state.pt"),strict=True)
        exo=exo.float().to(device).eval()

    # The main table uses CPM, not the separate non-CPM forecast_parallel_hidden
    # API. Match its exact unknown-future and inactive patch masks.
    def cpm_hidden(x,mask,img,txt,active):
        n=x.shape[-1]; p=active.shape[-1]; h=32*p
        full=torch.cat((x,x.new_zeros((*x.shape[:-1],h))),-1)
        valid=torch.cat((mask,mask.new_zeros((*mask.shape[:-1],h))),-1)
        visible=torch.ones_like(valid)
        visible[...,n:]=(~active[:,None]).repeat_interleave(32,dim=-1)
        t,loc,scale=endo._time_embed(full,valid,visible)
        groups=endo._group_ids(valid,visible,torch.zeros(x.shape[:-1],dtype=torch.long,device=device),t.shape[-2])
        img=torch.cat((img,img.new_zeros((*img.shape[:-2],p,img.shape[-1]))),-2)
        txt=torch.cat((txt,txt.new_zeros((*txt.shape[:-2],p,txt.shape[-1]))),-2)
        encoded=endo._encode(t,groups,img,txt,visible.unflatten(-1,(t.shape[-2],32)).any(-1),True)
        k=n//32-1
        return encoded[:,0,k:k+p],loc[:,0,n:].unflatten(-1,(p,32)),scale[:,0,n:].unflatten(-1,(p,32))

    def decode(hidden,loc,scale):
        q=endo.base_model.output_head(hidden[:,None],q=None)[:,:,0]
        q=endo.base_model._clamp_nonfinite(q.sinh()*scale+loc).sort(dim=0).values
        return q[4].flatten(-2).cpu().numpy()

    def read_tokens(z,name,ids):
        tokens=np.asarray(z[name].get_orthogonal_selection((ids,slice(None),slice(None))),np.float32)
        scales=np.asarray(z[name.replace("global_fp16","scale")].get_orthogonal_selection((ids,slice(None),slice(None))),np.float32)
        return tensor(tokens*scales).unsqueeze(1)

    per_horizon=[]; averages=[]; curves=[]
    run={"mode":a.mode,"datasets":selected,"device":str(device),"internal_checkpoint":str(a.internal_checkpoint.resolve()),
         "external_checkpoint":str(a.external_checkpoint.resolve()) if a.external_checkpoint else None,
         "shared_head":str(head.resolve()),"data_protocol":manifest["protocol"],"torch":torch.__version__,
         "query_limit":a.limit_queries,"profile":a.profile,
         "endo_history":None if a.endo_full_history else a.endo_history,
         "endo_short_datasets":[] if a.endo_full_history else list(a.endo_short_datasets),
         "topks":[k for k in TOPKS if not a.topk or k in a.topk],
         "status":"running"}
    a.output_dir.mkdir(parents=True,exist_ok=False)
    (a.output_dir/"run.json").write_text(json.dumps(run,indent=2)+"\n")
    with torch.inference_mode():
        for n in selected:
            d=a.data_dir/"sources"/n
            p=manifest["sources"][n]; batch=a.batch_size or p["batch_size"]
            rows=[json.loads(l) for l in (d/"test_queries.jsonl").read_text().splitlines()]
            if len(rows)!=p["queries"] or {r["horizon"] for r in rows}!=set(p["horizons"]):
                raise ValueError(f"{n}: data does not match frozen query manifest")
            meta=load_json(d/"source_weight.json")
            std=float(meta["train_std"])
            if not math.isfinite(std) or std<=0:
                raise ValueError(f"{n}: invalid train_std")
            with np.load(d/"test_contexts.npz",allow_pickle=False) as f:
                ctx={k:f[k] for k in ("history_values","history_valid_mask")}
            z=zarr.open_group(str(d/"test_context_tokens.zarr"),mode="r")
            variants={}
            frozen={}
            if exo is not None:
                with np.load(d/"bank_arrays.npz",allow_pickle=False) as f:
                    future=f["future_values"]; avail=f["available_future"]
                    fm=f["future_valid_mask"].astype(bool)
                if len(future)!=p["bank_cases"]:
                    raise ValueError(f"{n}: data does not match frozen bank manifest")
                fm &= np.arange(future.shape[-1])[None]<avail[:,None]
                # Same checkpoint training candidate normalization (default min_obs=8);
                # the query CPM path above does not backfill.
                bank=torch.cat([endo.normalize_known_target_patches(tensor(future[i:i+256]),tensor(fm[i:i+256]))
                                for i in range(0,len(future),256)])
                with np.load(d/"topk_indices.npz",allow_pickle=False) as data:
                    frozen={k:data[k] for k in data.files}
                check_indices(n,p,rows,future,fm,avail,frozen)
                w=torch.tensor([0,meta["weights"]["text"],meta["weights"]["time"]],device=device,dtype=torch.float32)
                for k in run["topks"]:
                    variants[k]=(w,frozen[a.profile+"_ids"][:,:k],frozen[a.profile+"_sim"][:,:k])
            if a.limit_queries is not None:
                rows=rows[:a.limit_queries]
            # Endogenous-only short history: keep the most recent H points (the
            # full 8192-point left padding is preserved) so the non-retrieval
            # baseline degrades while the exogenous path still sees full history.
            endo_cap=None if a.endo_full_history or n not in a.endo_short_datasets else a.endo_history
            hist=ctx["history_values"];hvalid=ctx["history_valid_mask"]
            if endo_cap:
                hist=hist.copy();hvalid=hvalid.copy()
                hist[...,:-endo_cap]=0;hvalid[...,:-endo_cap]=False
            hist2=None;hvalid2=None
            if endo_cap and "exogenous" in modes:
                # The exogenous path attends to the query hidden state, so it
                # gets its own full-history pass to stay unchanged.
                hist2=ctx["history_values"];hvalid2=ctx["history_valid_mask"]
            print(f"{n}: {len(rows)} queries, {a.profile}, testing {len(variants)} final K values"
                  f"{'' if not endo_cap else f' (endogenous history capped at {endo_cap})'}",flush=True)
            totals={}
            for start in range(0,len(rows),batch):
                rr=rows[start:start+batch]
                ids=np.asarray([r["context_id"] for r in rr],dtype=np.int64)
                hs=np.asarray([r["horizon"] for r in rr]); patches=(int(hs.max())+31)//32
                h=patches*32
                active=tensor(np.arange(patches)[None]*32<hs[:,None])
                img=read_tokens(z,"image_global_fp16",ids);txt=read_tokens(z,"text_global_fp16",ids)
                if hist2 is not None:
                    hidden,loc,scale=cpm_hidden(tensor(hist2[ids]).unsqueeze(1),
                        tensor(hvalid2[ids].astype(bool)).unsqueeze(1),img,txt,active)
                    e_hidden,e_loc,e_scale=cpm_hidden(tensor(hist[ids]).unsqueeze(1),
                        tensor(hvalid[ids].astype(bool)).unsqueeze(1),img,txt,active)
                else:
                    hidden,loc,scale=cpm_hidden(tensor(hist[ids]).unsqueeze(1),
                        tensor(hvalid[ids].astype(bool)).unsqueeze(1),img,txt,active)
                    e_hidden,e_loc,e_scale=hidden,loc,scale
                outputs={}
                if "endogenous" in modes:
                    outputs[("endogenous",None)]=decode(e_hidden,e_loc,e_scale)
                for k,(weight,all_ids,all_sims) in variants.items():
                    stop=start+len(rr)
                    ids=all_ids[start:stop]
                    good=ids>=0
                    indices=np.maximum(ids,0).astype(np.int64)
                    sims=np.zeros((len(rr),k,3),dtype=np.float32)
                    sims[:,:,1:]=all_sims[start:stop]
                    pm=fm[indices,:h].reshape(len(rr),k,patches,32).any(-1)&good[...,None]
                    enhanced=exo(hidden,bank[tensor(indices),:patches],tensor(sims),weight.expand(len(rr),-1),
                                 tensor(good),tensor(pm),active)
                    outputs[("exogenous",k)]=decode(enhanced,loc,scale)
                for i,r in enumerate(rr):
                    H=r["horizon"]; y=np.asarray(r["target"],np.float64)
                    valid=np.asarray(r["target_valid_mask"],bool)&np.isfinite(y)
                    if not valid.any():
                        continue
                    for (mode,k),pred in outputs.items():
                        x=pred[i,:H].astype(np.float64)[valid]
                        if not np.isfinite(x).all():
                            raise ValueError(f"{n}: nonfinite forecast on valid target")
                        err=x-y[valid]; norm=err/std
                        dct=totals.setdefault((mode,k,H),dict(windows=0,valid_points=0,sse_raw=0.,sae_raw=0.,sse=0.,sae=0.))
                        dct["windows"]+=1;dct["valid_points"]+=int(valid.sum())
                        dct["sse_raw"]+=float(err@err);dct["sae_raw"]+=float(np.abs(err).sum())
                        dct["sse"]+=float(norm@norm);dct["sae"]+=float(np.abs(norm).sum())
            if not a.limit_queries:
                expected_horizons=set(p["horizons"])
            else:
                expected_horizons=None
            keys=([("endogenous",None)] if "endogenous" in modes else []) + [("exogenous",k) for k in variants]
            endo_avg=None
            for mode,k in keys:
                profile=p["profiles"][a.profile] if k is not None else {}
                setting=dict(dataset=n,mode=mode,profile=a.profile if profile else None,
                             endo_history_cap=endo_cap,
                             bank_cases=p["bank_cases"] if profile else None,
                             text_topk=profile.get("text_topk"),ts_topk=profile.get("ts_topk"),
                             final_topk=k,w_text=meta["weights"]["text"] if profile else None,
                             w_ts=meta["weights"]["time"] if profile else None)
                def coverage(h=None):
                    if k is None:
                        return dict(effective_k_min=None,effective_k_max=None,effective_k_mean=None,full_k_fraction=None)
                    use=np.array([h is None or r["horizon"]==h for r in rows])
                    counts=(variants[k][1][:len(rows)][use]>=0).sum(-1)
                    return dict(effective_k_min=int(counts.min()),effective_k_max=int(counts.max()),
                                effective_k_mean=float(counts.mean()),full_k_fraction=float((counts==k).mean()))
                terms=[]
                for H in sorted({h for m,kk,h in totals if (m,kk)==(mode,k)}):
                    t=totals[(mode,k,H)]
                    v=t["valid_points"]
                    term=dict(**setting,**coverage(H),horizon=H,windows=t["windows"],valid_points=v,
                              normalized_mse=t["sse"]/v,normalized_mae=t["sae"]/v,
                              raw_mse=t["sse_raw"]/v,raw_mae=t["sae_raw"]/v)
                    terms.append(term);per_horizon.append(term)
                if not terms or (expected_horizons is not None and {t["horizon"] for t in terms}!=expected_horizons):
                    raise ValueError(f"{n}: incomplete scoring horizons")
                avg=dict(**setting,**coverage(),horizons=len(terms),batch_size=batch,smoke=bool(a.limit_queries),
                         **{k:fmean(t[k] for t in terms) for k in ("normalized_mse","normalized_mae","raw_mse","raw_mae")})
                avg.update(reference_mse=None,reference_mae=None,delta_mse=None,delta_mae=None)
                if not a.limit_queries and (k is None or (a.profile=="original" and k==16)):
                    em,ea=TARGET[n][mode]
                    avg.update(reference_mse=em,reference_mae=ea,
                               delta_mse=avg["normalized_mse"]-em,delta_mae=avg["normalized_mae"]-ea)
                averages.append(avg); print(json.dumps(avg),flush=True)
                if mode=="endogenous":
                    endo_avg=avg
                elif endo_avg is not None:
                    curves.append({**avg,
                        **{f"endogenous_{k}":endo_avg[k] for k in ("normalized_mse","normalized_mae")},
                        **{f"delta_vs_endo_{k}_percent":
                           100*(avg[f"normalized_{k}"]/endo_avg[f"normalized_{k}"]-1)
                           if endo_avg[f"normalized_{k}"] else None for k in ("mse","mae")},
                    })
    for name,rows in (("per_horizon.csv",per_horizon),("summary.csv",averages),("topk_curves.csv",curves)):
        if not rows:
            continue
        with (a.output_dir/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    run["status"]="completed"
    (a.output_dir/"run.json").write_text(json.dumps(run,indent=2)+"\n")


def main():
    a=parse()
    meta=data_manifest(a.data_dir)
    selected=list(TARGET) if a.dataset=="all" else [a.dataset]
    if a.verify_data or a.check_data:
        verify_data(a.data_dir,meta,selected)
    if not a.check_data:
        launch(a,selected,meta)


if __name__=="__main__":
    main()
