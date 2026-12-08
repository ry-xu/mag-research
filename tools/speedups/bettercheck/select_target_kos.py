#!/usr/bin/env python3
"""
Extracts the top 2,048 highest-gain & module-essential KEGG Orthologs (KOs) and
64 core KEGG Pathway/Module membership masks strictly from Stock CheckM2's static
model & JSON metadata (ZERO genome data used!).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb

CHECKM2_SRC = os.environ.get("CHECKM2_SRC", "")
if CHECKM2_SRC and CHECKM2_SRC not in sys.path:
    sys.path.insert(0, CHECKM2_SRC)

from checkm2.defaultValues import DefaultValues as DV


def main() -> None:
    out_dir = Path(os.environ.get("BETTERCHECK_DATA_DIR", Path(__file__).resolve().parent / "data"))
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(DV.FEATURE_ORDER_LOCATION) as fh:
        fo = json.load(fh)
    with open(DV.PATH_CATEGORY_MAPPING_LOCATION) as fh:
        pcm_raw = json.load(fh)
    with open(DV.MODULE_DEFINITION_LOCATION) as fh:
        mod_defs = json.load(fh)

    meta_cols = list(fo["Metadata"])     # 22
    ko_genes = list(fo["KO_Genes"])      # 19999
    path_cols = list(fo["KO_Pathways"])  # 416
    mod_cols = list(fo["KO_Modules"])    # 757
    cat_cols = list(fo["KO_Categories"]) # 47

    b_comp = lgb.Booster(model_file=DV.GENERAL_MODEL_COMP_LOCATION)
    b_cont = lgb.Booster(model_file=DV.MODEL_CONT_LOCATION)

    gain_comp = b_comp.feature_importance(importance_type="gain")
    gain_cont = b_cont.feature_importance(importance_type="gain")
    split_comp = b_comp.feature_importance(importance_type="split")
    split_cont = b_cont.feature_importance(importance_type="split")

    # Normalize gains so COMP and CONT contribute equally
    norm_gain = (gain_comp / max(1.0, gain_comp.max())) + (gain_cont / max(1.0, gain_cont.max())) + \
                0.15 * ((split_comp / max(1.0, split_comp.max())) + (split_cont / max(1.0, split_cont.max())))

    ko_scores = {k: 0.0 for k in ko_genes}
    for i, k in enumerate(ko_genes):
        ko_scores[k] += float(norm_gain[len(meta_cols) + i]) * 10.0

    # Propagate pathway/module/category importance down to member KOs so top modules are 100% covered!
    offset_path = len(meta_cols) + len(ko_genes)
    offset_mod = offset_path + len(path_cols)
    offset_cat = offset_mod + len(mod_cols)

    # pcm_raw is dict of column -> {row_idx: val} or list of dicts
    import pandas as pd
    pcm = pd.DataFrame(pcm_raw)

    path_scores = []
    for j, pv in enumerate(path_cols):
        sc = float(norm_gain[offset_path + j])
        members = [x for x in pcm[pcm["KO_Pathways"] == pv]["Kegg_ID"].values if x in ko_scores]
        path_scores.append((sc, "PATH:" + pv, members))
        if members and sc > 0:
            per_k = sc / max(4.0, len(members) ** 0.5)
            for m in members:
                ko_scores[m] += per_k

    mod_scores = []
    for j, mv in enumerate(mod_cols):
        sc = float(norm_gain[offset_mod + j])
        members = [x for x in mod_defs.get(mv, []) if x in ko_scores]
        mod_scores.append((sc, "MOD:" + mv, members))
        if members and sc > 0:
            per_k = (sc * 2.0) / max(3.0, len(members) ** 0.5)
            for m in members:
                ko_scores[m] += per_k

    cat_scores = []
    for j, cv in enumerate(cat_cols):
        sc = float(norm_gain[offset_cat + j])
        members = [x for x in pcm[pcm["KO_Categories"] == cv]["Kegg_ID"].values if x in ko_scores]
        cat_scores.append((sc, "CAT:" + cv, members))

    # Select top 2048 KOs
    ranked_kos = sorted(ko_genes, key=lambda k: (-ko_scores[k], k))
    selected_kos = ranked_kos[:2048]
    sel_idx = {k: i for i, k in enumerate(selected_kos)}

    # Select top 64 non-empty groups (32 top modules + 24 top pathways + 8 top categories)
    mod_scores.sort(key=lambda x: -x[0])
    path_scores.sort(key=lambda x: -x[0])
    cat_scores.sort(key=lambda x: -x[0])

    selected_groups = []
    for pool, limit in [(mod_scores, 32), (path_scores, 24), (cat_scores, 8)]:
        got = 0
        for sc, gname, members in pool:
            mapped = sorted({sel_idx[m] for m in members if m in sel_idx})
            if len(mapped) >= 2:
                selected_groups.append((gname, len(members), mapped))
                got += 1
                if got >= limit:
                    break

    with open(out_dir / "target_kos_2048.tsv", "w") as fh:
        for i, k in enumerate(selected_kos):
            fh.write(f"{i}\t{k}\t{ko_scores[k]:.6f}\n")

    with open(out_dir / "kegg_groups_64.tsv", "w") as fh:
        for gi, (gname, orig_len, mapped) in enumerate(selected_groups):
            fh.write(f"{gi}\t{gname}\t{len(mapped)}\t{','.join(map(str, mapped))}\n")

    print(f"[select_target_kos] Selected {len(selected_kos)} KOs and {len(selected_groups)} KEGG groups -> {out_dir}")


if __name__ == "__main__":
    main()
