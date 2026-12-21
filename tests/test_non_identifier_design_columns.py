"""Regression tests for quoting non-identifier and keyword column names in generated formulas."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import sc


def test_resolve_sample_design_quotes_non_identifier_and_keyword_columns():
    obs = pd.DataFrame(
        {
            "donor-id": ["d0", "d0", "d1", "d1", "d2", "d2"],
            "donor-num": [101, 101, 202, 202, 303, 303],
            "treat-arm": ["ctrl", "stim"] * 3,
            "class": ["a", "a", "b", "b", "a", "a"],
            "treatment": ["ctrl", "ctrl", "stim", "stim", "ctrl", "ctrl"],
            "donor": ["d0", "d0", "d1", "d1", "d2", "d2"],
        },
        index=[f"c{i}" for i in range(6)],
    )
    adata = ad.AnnData(np.zeros((6, 2), dtype=np.float32), obs=obs)

    # Unpaired hyphenated + Python keyword columns
    s_key, design, contrast = sc._resolve_sample_design(
        adata.copy(), condition="class", donor="donor-id", sample_key=None, design=None, auto_contrast=True,
    )
    assert (s_key, design, contrast) == ("donor-id", '~ Q("class")', 'Q("class")')

    # Paired hyphenated string donor
    s_key2, design2, contrast2 = sc._resolve_sample_design(
        adata.copy(), condition="treat-arm", donor="donor-id", sample_key=None, design=None, auto_contrast=True,
    )
    assert (s_key2, design2, contrast2) == ("panbiota_sample", '~ Q("treat-arm") + Q("donor-id")', 'Q("treat-arm")')

    # Paired hyphenated numeric donor wraps Q() inside C()
    s_key3, design3, contrast3 = sc._resolve_sample_design(
        adata.copy(), condition="treat-arm", donor="donor-num", sample_key=None, design=None, auto_contrast=True,
    )
    assert (s_key3, design3, contrast3) == ("panbiota_sample", '~ Q("treat-arm") + C(Q("donor-num"))', 'Q("treat-arm")')

    # External donor_metadata with spaced column
    ext = pd.DataFrame({"cell group": ["a", "b", "a"]}, index=["d0", "d1", "d2"])
    s_key4, design4, contrast4 = sc._resolve_sample_design(
        adata.copy(), condition="cell group", donor="donor-id", sample_key=None, design=None,
        donor_metadata=ext, auto_contrast=True,
    )
    assert (s_key4, design4, contrast4) == ("donor-id", '~ Q("cell group")', 'Q("cell group")')

    # Valid Python identifiers stay unquoted
    s_key5, design5, contrast5 = sc._resolve_sample_design(
        adata.copy(), condition="treatment", donor="donor", sample_key=None, design=None, auto_contrast=True,
    )
    assert (s_key5, design5, contrast5) == ("donor", "~ treatment", "treatment")


def _make_paired_hyphenated_adata() -> ad.AnnData:
    rng = np.random.default_rng(23)
    donors = [f"d{i}" for i in range(4) for _ in range(20)]
    conds = (["ctrl"] * 10 + ["stim"] * 10) * 4
    n = len(donors)
    X = sp.csr_matrix(rng.poisson(4.0, size=(n, 10)).astype(np.float32))
    obs = pd.DataFrame({"donor-id": donors, "treat-arm": conds}, index=[f"cell_{i}" for i in range(n)])
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(10)]))
    adata.layers["counts"] = X.copy()
    adata.obsm["X_panbiota"] = rng.normal(size=(n, 4)).astype(np.float32)
    return adata


def test_quoted_generated_design_runs_in_isocline():
    pytest.importorskip("isocline")
    adata = _make_paired_hyphenated_adata()
    out_de = pb.de(adata, donor="donor-id", condition="treat-arm", basis=None, copy=True)
    assert len(out_de.uns["panbiota_de"]) == 10
    assert np.all(np.isfinite(out_de.uns["panbiota_de"]["log2fc"].to_numpy()))


def test_quoted_generated_design_runs_in_fulcrum():
    pytest.importorskip("fulcrum")
    adata = _make_paired_hyphenated_adata()
    out_da = pb.da(adata, donor="donor-id", condition="treat-arm", align="none", n_draws=32, seed=0, copy=True)
    assert np.all(np.isfinite(out_da.obs["panbiota_da_lfc"].to_numpy()))
