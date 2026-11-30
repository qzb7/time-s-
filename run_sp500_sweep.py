#!/usr/bin/env python3
"""Evaluate final retrieval TopK for all eight TS-containing SP500 combinations."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
COMBOS=("ts","ts_image","ts_text","ts_table","ts_image_text","ts_image_table","ts_text_table","ts_image_text_table")
NAMES=("image","text","ts","table")
HORIZONS=(24,48,96)
FIGURE=dict(zip(COMBOS,(4,6,16,16,6,20,8,8)))
GRID={1:(2,4,6,8,10),2:(4,6,8,10,12,16,20),
      3:(4,6,8,10,12,16,20,24,26,30),4:(4,6,8,10,12,16,20,24,28,32,36,40)}
METRICS=("normalized_mse","normalized_mae","raw_mse","raw_mae")


def read(path):
    return json.loads(path.read_text())


def write_json(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def write_csv(path,rows):
    if not rows:
        return
    tmp=path.with_suffix(".tmp.csv")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def group_best(rows):
    by=defaultdict(list)
    for r in rows:
        if r["combo"]!="internal":
            by[r["combo"]].append(r)
    return [min(by[c],key=lambda r:(r["normalized_mse"],r["normalized_mae"],r["final_topk"]))
            for c in COMBOS if c in by]


def report_archive(a,archive):
    out=[]
    for r in archive["trials"]:
        if a.combo and r["combo"] not in a.combo:
            continue
        if a.topk and r["final_topk"] not in a.topk:
            continue
        c=r["combo"]; w=archive["weights"][c]["by_horizon"]
        weights={n:fmean(dict(zip(w[str(h)]["active_modalities"],w[str(h)]["weights"])).get(n,0.)
                         for h in HORIZONS) for n in NAMES}
        out.append(dict(combo=c,final_topk=r["final_topk"],normalized_mse=r["external_mse"],
                        normalized_mae=r["external_mae"],internal_mse=r["internal_mse"],
                        internal_mae=r["internal_mae"],**{f"w_{n}":weights[n] for n in NAMES},archive=r["archive"]))
    if not out:
        raise ValueError("No complete archived trial matches the request")
    a.output_dir.mkdir(parents=True,exist_ok=False)
    write_csv(a.output_dir/"archived_trials.csv",out)
    write_csv(a.output_dir/"archived_best.csv",group_best(out))
    print(f"Saved {len(out)} archived trials. No model inference.",flush=True)


def build_plan(a,archive):
    plan={}
    for c in COMBOS:
        if a.combo and c not in a.combo:
            continue
        n=len(c.split("_"))
        if a.topk:
            ks=sorted({k for k in a.topk if k<=10*n})
        elif a.grid=="figure":
            ks=[FIGURE[c]]
        elif a.grid=="archived":
            ks=sorted(r["final_topk"] for r in archive["trials"] if r["combo"]==c)
        else:
            ks=sorted(set(GRID[n]) | {r["final_topk"] for r in archive["trials"] if r["combo"]==c})
        if not ks:
            print(f"Skipping {c}: final TopK must be <= {10*n} under per-modality Top10",flush=True)
            continue
        plan[c]=ks
    if not plan:
        raise ValueError("No feasible combination/TopK to evaluate")
    return plan


def rerank(np,similarities,available4,query_available,shortlists,retrieval_grw,maxk):
    active=retrieval_grw["active_indices"]
    weights=np.asarray(retrieval_grw["weights"],dtype=np.float32)
    result=np.full((len(similarities),maxk),-1,dtype=np.int64)
    for i,sim in enumerate(similarities):
        w=np.zeros(4,np.float32)
        w[active]=weights
        w*=query_available[i]
        if w.sum()==0:
            w[2]=1.
        w/=w.sum()
        pieces=[shortlists[j][i] for j in active if w[j]>0]
        candidate=np.unique(np.concatenate(pieces))
        if len(candidate)==0:
            raise ValueError("No retrieval candidate")
        score=(((sim[candidate]+1)/2)*w*available4[candidate]).sum(axis=-1)
        final=candidate[np.argsort(-score,kind="stable")[:maxk]]
        result[i,:len(final)]=final
    return result


def test_sp500(a,root,archive,plan):
    import numpy as np
    import torch
    from run_table1 import Model, Scorer, StockBank, load, unit, contexts

    # These are the original SP500 eval inputs and frozen global train bank.
    cfg=read(root/"dataset.json")
    bank=load(root/"global_bank.npz")
    assert len(cfg["records"])==35 and list(cfg["horizons"])==list(HORIZONS)
    assert len(bank["future"])==1750 and set(cfg["histories"])=={256}
    assert np.unique(bank["stock_names"],return_counts=True)[1].tolist()==[50]*35
    assert read(root/"global_horizon_retrieval_grw.json")["by_horizon"] == archive["weights"]["ts_image_text_table"]["by_horizon"]
    np_keys=[unit(bank[k]) for k in ("image_raw","text_raw","ts256_raw","table_raw")]
    availability=np.column_stack([bank["available"],bank["table_available"]]).astype(bool)
    eligible=[np.flatnonzero(availability[:,i]) for i in range(4)]
    all_variants=[("internal",0),*((c,k) for c,ks in plan.items() for k in ks)]
    by_k=defaultdict(list)
    for c,ks in plan.items():
        for k in ks:
            by_k[k].append(c)
    selected=cfg["records"][:a.stock_limit]
    internal_history=256 if a.internal_full_history else a.internal_history
    progress=a.output_dir/"per_stock_progress"
    progress.mkdir(exist_ok=True)
    all_rows=[]
    anchor_good=anchor_total=0
    m=None
    cached_targets={}
    with torch.inference_mode():
        for ri,record in enumerate(selected):
            sym=record["symbol"];sp=root/("SP500_"+sym)
            result=progress/(sym+".json")
            if result.exists():
                previous=read(result)
                all_rows.extend(previous["rows"])
                anchor_good+=previous["anchor_matches"];anchor_total+=previous["anchor_queries"]
                continue
            if m is None:
                m=Model(a,True)
                for h in HORIZONS:
                    p=(h+31)//32
                    v=bank["future"][:,:p*32].copy()
                    fm=bank["future_mask"][:,:p*32].astype(bool)
                    fm[:,h:]=False
                    v[~fm]=0.
                    features=torch.cat([m.endo.normalize_known_target_patches(m.tensor(v[i:i+256]),
                                         m.tensor(fm[i:i+256])) for i in range(0,len(v),256)])
                    cached_targets[h]=(features,m.tensor(fm.reshape(len(v),p,32).any(-1)))
            raw=load(sp/"series.npz");mask=raw["mask"].astype(bool)
            v=np.where(mask,raw["values"],0).astype(np.float32)
            orig=StockBank(m,sp,"SP500",bank)
            t=load(sp/"table_embeddings.npz")
            frozen=load(root.parent/"figure_indices"/(sym+".npz")) if a.grid=="figure" else None
            tableid={int(c):int(i) for c,i in zip(t["cuts"],t["table_ids"])}
            stockrows=[]
            sgood=stotal=0
            for h in HORIZONS:
                p=(h+31)//32
                rows=load(sp/f"queries_256_{h}.npz")
                cuts,edges=rows["cuts"],rows["offsets"]
                if frozen is not None:
                    np.testing.assert_array_equal(frozen[f"h{h}_cuts"],cuts)
                cap=min(len(cuts),a.limit_queries or len(cuts))
                if a.batch_size is not None:
                    edges=np.r_[np.arange(0,cap,a.batch_size),cap]
                scorers={ck:Scorer() for ck in all_variants}
                use=defaultdict(lambda:[0,0])
                features,feature_available=cached_targets[h]
                for i,j in zip(edges[:-1],edges[1:]):
                    if i>=cap:
                        break
                    j=min(j,cap)
                    cc=cuts[i:j]; b=len(cc)
                    # External path is untouched: the frozen 256-point window
                    # feeds the encoder, the TS query encoder and the output-head
                    # scaler, exactly as in the original implementation.
                    x,xm=contexts(v,mask,cc,256)
                    z,loc,s=m.hidden(x,xm,h)
                    if internal_history<256:
                        # Internal baseline: only its encoder hidden state sees the
                        # shorter window. loc/scale stay those of the 256-point
                        # pass, so the exogenous forecasts cannot drift.
                        xs,xms=contexts(v,mask,cc,internal_history)
                        zi,_,_=m.hidden(xs,xms,h)
                    else:
                        zi=z
                    ix=cc[:,None]+np.arange(h); y,ym=v[ix],mask[ix]
                    scorers["internal",0].update(m.decode(zi,loc,s,h),y,ym,True)
                    qr,q3=orig.modalities(cc)
                    qr.append(m.embed_ts(x,xm,4))
                    ti=np.array([tableid.get(int(c),-1) for c in cc]);tg=ti>=0
                    tab=np.zeros((b,t["raw"].shape[-1]),np.float32)
                    tab[tg]=t["raw"][ti[tg]]
                    qr.append(unit(tab))
                    q4=np.column_stack([q3,tg])
                    sim=np.stack([q@k.T for q,k in zip(qr,np_keys)],-1).clip(-1,1)
                    shortlists=[e[np.argsort(-sim[:,e,mod],axis=-1,kind="stable")[:,:10]] for mod,e in enumerate(eligible)]
                    if frozen is None:
                        ranked={c:rerank(np,sim,availability,q4,shortlists,
                                        archive["weights"][c]["by_horizon"][str(h)],max(ks)) for c,ks in plan.items()}
                    else:
                        ranked={}
                        for c,ks in plan.items():
                            ranked[c]=frozen[f"h{h}_{c}"][i:j].astype(np.int64)
                            assert ranked[c].shape==(b,ks[0]) and (ranked[c]>=0).all() and (ranked[c]<len(availability)).all()
                            for rr in ranked[c]:
                                _, first=np.unique(rr,return_index=True)
                                rr[~np.isin(np.arange(len(rr)),first)]=-1
                    if 8 in plan.get("ts_image_text_table",[]):
                        check=ranked["ts_image_text_table"][:,:8].copy()
                        check[check<0]=np.broadcast_to(check[:,:1],check.shape)[check<0]
                        sgood+=int((check==rows["candidate_ids"][i:j]).all(-1).sum())
                        stotal+=b
                    # Preserve the original three relation channels, independent of the retrieval combo.
                    relation=orig.w[None]*q3
                    relation/=relation.sum(-1,keepdims=True)
                    for k,combos in by_k.items():
                        for start in range(0,len(combos),a.variant_batch):
                            chunk=combos[start:start+a.variant_batch]; nc=len(chunk)
                            ids=np.stack([ranked[c][:,:k] for c in chunk])
                            valid=ids>=0
                            safe=np.maximum(ids,0)
                            ss=sim[np.arange(b)[None,:,None],safe,:3].reshape(nc*b,k,3)
                            take=m.tensor(safe.reshape(nc*b,k))
                            cm=valid.reshape(nc*b,k)
                            cpm=feature_available[take] & m.tensor(cm)[...,None]
                            exo=m.enhance(z.repeat(nc,1,1),features[take],ss,np.tile(relation,(nc,1)),cm,cpm)
                            pred=m.decode(exo,loc.repeat(nc,1,1),s.repeat(nc,1,1),h).reshape(nc,b,h)
                            for idx,c in enumerate(chunk):
                                scorers[c,k].update(pred[idx],y,ym,True)
                                count=valid[idx].sum(-1)
                                use[c,k][0]+=int(count.sum())
                                use[c,k][1]+=int((count==k).sum())
                for (c,k),sc in scorers.items():
                    n,f=use[c,k]
                    stockrows.append(dict(combo=c,final_topk=k,symbol=sym,horizon=h,**sc.metrics(record["scoring_std"]),
                                          effective_k_sum=n,full_k_count=f))
            write_json(result,dict(rows=stockrows,anchor_matches=sgood,anchor_queries=stotal))
            all_rows.extend(stockrows);anchor_good+=sgood;anchor_total+=stotal
            print(f"Completed {sym}: {ri+1}/{len(selected)} stocks",flush=True)
    return all_rows,anchor_good,anchor_total


def summarize(a,archive,stock):
    by=defaultdict(list)
    for r in stock:
        by[r["combo"],r["final_topk"],r["horizon"]].append(r)
    expected=a.stock_limit or 35
    ref={(r["combo"],r["final_topk"]):r for r in archive["trials"]}
    per=[]
    for (c,k,h),r in sorted(by.items()):
        if len(r)!=expected:
            raise ValueError(f"Incomplete stock coverage for {c}/{k}/{h}")
        windows=sum(x["windows"] for x in r)
        archived=None if a.smoke else ref.get((c,k) if k else ("ts",FIGURE["ts"]))
        reference=archived["horizons"][str(h)][("external" if k else "internal")+"_mse"] if archived else None
        per.append(dict(combo=c,final_topk=k,horizon=h,stocks=len(r),windows=windows,
                        valid_points=sum(x["valid_points"] for x in r),
                        **{m:fmean(x[m] for x in r) for m in METRICS},
                        effective_k_mean=sum(x["effective_k_sum"] for x in r)/windows if k else None,
                        full_k_fraction=sum(x["full_k_count"] for x in r)/windows if k else None,reference_mse=reference))
    groups=defaultdict(list)
    for r in per:
        groups[r["combo"],r["final_topk"]].append(r)
    final=[]
    for (c,k),r in groups.items():
        assert {x["horizon"] for x in r}==set(HORIZONS)
        refm=fmean(x["reference_mse"] for x in r) if r[0]["reference_mse"] is not None else None
        avg={m:fmean(x[m] for x in r) for m in METRICS}
        final.append(dict(combo=c,final_topk=k,horizons=len(r),stocks=expected,smoke=a.smoke,**avg,
                          effective_k_mean=fmean(x["effective_k_mean"] for x in r) if k else None,
                          full_k_fraction=fmean(x["full_k_fraction"] for x in r) if k else None,
                          reference_mse=refm,delta_mse=avg["normalized_mse"]-refm if refm is not None else None))
    write_csv(a.output_dir/"per_stock.csv",stock)
    write_csv(a.output_dir/"per_horizon.csv",per)
    write_csv(a.output_dir/"summary.csv",final)
    write_csv(a.output_dir/"best_by_combo.csv",group_best(final))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=HERE/"data")
    p.add_argument("--combo",choices=COMBOS,nargs="+")
    p.add_argument("--topk",type=int,nargs="+")
    p.add_argument("--grid",choices=("sweep","figure","archived"),default="sweep")
    p.add_argument("--report-archive",action="store_true")
    p.add_argument("--internal-checkpoint",type=Path)
    p.add_argument("--external-checkpoint",type=Path)
    p.add_argument("--ts-checkpoint",type=Path)
    p.add_argument("--clip-checkpoint",type=Path)
    p.add_argument("--device",default="auto",
                   help="auto (NPU > CUDA > CPU), npu, cuda, or cpu (default: auto)")
    p.add_argument("--npu-id",type=int,default=None,
                   help="Accelerator index for NPU/CUDA; default 0")
    p.add_argument("--batch-size",type=int)
    p.add_argument("--variant-batch",type=int,default=4)
    p.add_argument("--stock-limit",type=int)
    p.add_argument("--limit-queries",type=int)
    p.add_argument("--internal-history",type=int,default=256,
                   help="History length in points for the internal (no-retrieval) encoder "
                        "(default: 256); retrieval, TS query and scaler keep the original 256-point window")
    p.add_argument("--internal-full-history",action="store_true",
                   help="Feed the internal baseline the same input as the original implementation")
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if any(not 1<=x<=40 for x in (a.topk or [])):
        p.error("--topk must be in 1..40")
    if a.topk and a.grid!="sweep" and not a.report_archive:
        p.error("--topk is for a custom sweep, not the archived/figure grid")
    if any(x is not None and x<1 for x in (a.variant_batch,a.stock_limit,a.limit_queries,a.batch_size)):
        p.error("Batch sizes and limits must be positive")
    if a.internal_history<32:
        p.error("--internal-history must be at least 32 points (one patch)")
    if a.stock_limit and a.stock_limit>35:
        p.error("--stock-limit must be <=35")
    archive=read(a.data_dir/"archived_trials.json")
    if a.report_archive:
        report_archive(a,archive)
        return
    if not a.internal_checkpoint or not a.external_checkpoint:
        p.error("Both prediction checkpoint paths are required for inference")
    a.shared_head=a.external_checkpoint/"shared_head_state.pt"
    a.ts_checkpoint=a.ts_checkpoint or a.data_dir/"encoders/ts"
    a.clip_checkpoint=a.clip_checkpoint or a.data_dir/"encoders/ViT-B-32.pt"
    for f in (a.internal_checkpoint/"model.safetensors",a.external_checkpoint/"external_rag_state.pt",
              a.shared_head,a.ts_checkpoint/"model.safetensors",a.clip_checkpoint):
        if not f.is_file():
            p.error(f"Missing required asset: {f}")
    a.smoke=bool(a.stock_limit or a.limit_queries)
    plan=build_plan(a,archive)
    from run_table1 import resolve_device
    import torch
    torch.set_num_threads(2)
    # TF32 / cudnn flags exist only on CUDA builds; guard so torch_npu builds work.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    a.resolved_device=resolve_device(a.device,a.npu_id)
    print(f"Device: {a.resolved_device}",flush=True)
    run_config={k:str(getattr(a,k).resolve()) for k in ("data_dir","internal_checkpoint","external_checkpoint","ts_checkpoint","clip_checkpoint")}
    run_config.update(plan=plan,grid=a.grid,device=str(a.resolved_device),batch_size=a.batch_size,variant_batch=a.variant_batch,
                      stock_limit=a.stock_limit,limit_queries=a.limit_queries,smoke=a.smoke,
                      internal_history=None if a.internal_full_history else a.internal_history)
    run_file=a.output_dir/"run.json"
    if a.resume:
        if not run_file.is_file() or read(run_file)["config"]!=run_config:
            p.error("Resume requires an existing run with exactly the same parameters")
    else:
        a.output_dir.mkdir(parents=True,exist_ok=False)
        write_json(run_file,dict(status="running",config=run_config))
    stock,matched,total=test_sp500(a,a.data_dir/"SP500",archive,plan)
    summarize(a,archive,stock)
    write_json(run_file,dict(status="completed",config=run_config,
                             archived_top8_exact_candidate_order=dict(matches=matched,queries=total)))


if __name__=="__main__":
    main()
