"""`inference_status` and doublet-probability provenance recorded by the AnnData wrappers."""
import types
from types import SimpleNamespace as NS
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import panbiota as pb
from panbiota import schema


def _adata():
    obs = pd.DataFrame({"donor": list("aabbccdd"), "condition": list("xxxxyyyy")}, index=[f"c{i}" for i in range(8)])
    adata = ad.AnnData(np.ones((8, 3), dtype=np.float32), obs=obs, var=pd.DataFrame(index=["g0", "g1", "g2"]))
    adata.obsm["X_panbiota"] = np.zeros((8, 2), dtype=np.float32)
    return adata


def _meta(tmp_path, step, backend, *args, **kwargs):
    """Run a wrapper on a fake backend; return its recorded meta after checking the .h5ad round-trip."""
    with mock.patch("panbiota.sc.load_backend", return_value=(backend, pb.TOOLS_BY_KEY[step], "0")):
        out = getattr(pb, step)(*args, **kwargs)
    saved = out.copy()
    saved.obs = saved.obs.select_dtypes(exclude="Float64")  # anndata cannot write nullable floats.
    saved.write_h5ad(tmp_path / "out.h5ad")
    meta = schema.get_history(out)[-1]["meta"]
    assert schema.get_history(ad.read_h5ad(tmp_path / "out.h5ad"))[-1]["meta"] == meta
    return meta


def _da(regime="exact_stratified_permutation", **extra):
    def fit(target, **_):
        target.obs[["fulcrum_da_lfc", "fulcrum_da_fdr", "fulcrum_da_sig"]] = 0
        return NS(contrast_name="x", da_sig=np.zeros(8), n_leaves=1, calibration_regime=regime, **extra)

    return NS(fit=fit)


DE = NS(de=lambda *a, **k: NS(table=pd.DataFrame({"se": [0.1], "padj": [1.0]}), diagnostics={}))
GRN = NS(fit=lambda *a, **k: NS(tf_names=["g0"], gene_names=["g0"], selected=np.zeros(1), to_anndata=lambda *a, **k: None))


@pytest.mark.parametrize("pseudotime, component, status, reason", [
    (np.linspace(0, 1, 8), {"orientation_identifiable": True}, "completed", None),
    (np.linspace(0, 1, 8), {"orientation_identifiable": False}, "completed", "rheon_orientation_unidentifiable"),
    (np.nan, {"regime": "pure_cycle"}, "completed", "rheon_no_oriented_trajectory"),
    (np.nan, {}, "unavailable", "rheon_abstained"),
    (np.nan, {"regime": "acyclic"}, "unavailable", "pseudotime_constant_or_nan"),
])
def test_traj_status(tmp_path, pseudotime, component, status, reason):
    def fit_anndata(target, **_):
        target.obs["rheon_pseudotime"] = pseudotime
        target.uns["rheon"] = {"summary": {"abstained": not component, "components": {"0": component}}}
        return target, None

    meta = _meta(tmp_path, "traj", NS(fit_anndata=fit_anndata), _adata())
    assert meta == {"inference_status": status, "pseudotime_uncertainty": reason}


@pytest.mark.parametrize("backend, status, n_sig", [
    (_da(n_draws_used=9), "completed", 0),
    (_da(n_draws_used=0), "unavailable", None),
    (_da("empty_latent"), "unavailable", None),
])
def test_da_status(tmp_path, backend, status, n_sig):
    meta = _meta(tmp_path, "da", backend, _adata(), donor="donor", condition="condition")
    assert (meta["inference_status"], meta["n_sig_cells"]) == (status, n_sig)


@pytest.mark.parametrize("run_svgs, status", [(True, "completed"), (False, "disabled")])
def test_spatial_status(tmp_path, run_svgs, status):
    def fit_anndata(target, **_):
        target.obs["solstice_domain"] = "0"

    solstice, io = types.ModuleType("solstice"), types.ModuleType("solstice.anndata_io")
    solstice.anndata_io, solstice.SOLSTICE = io, lambda **_: NS(fit_anndata=fit_anndata)
    io._is_raw_integer_counts = lambda X: False
    with mock.patch.dict("sys.modules", {"solstice": solstice, "solstice.anndata_io": io}):
        meta = _meta(tmp_path, "spatial", solstice, _adata(), run_svgs=run_svgs)
    assert meta == {"inference_status": status, "n_domains": 1}


@pytest.mark.parametrize("n_cells, status", [(8, "completed"), (0, "unavailable")])
def test_segment_status(tmp_path, n_cells, status):
    res = NS(n_cells=n_cells, n_transcripts=9, assigned_fraction=0, to_anndata=lambda *a, **k: _adata()[:n_cells].copy())
    backend = NS(load_transcripts=lambda *a, **k: dict.fromkeys(("x", "y", "gene_id")), segment=lambda *a, **k: res)
    assert _meta(tmp_path, "segment", backend, "tx.csv")["inference_status"] == status


@pytest.mark.parametrize("step, backend", [("da", _da()), ("de", DE), ("grn", GRN)])
@pytest.mark.parametrize("probs, expected", [
    (None, None),
    (np.array([0.25, 0.75, np.nan, np.inf] * 2, dtype=np.float32), {"n_finite": 4, "mean": 0.5, "max": 0.75}),
    (pd.array([0.25, 0.75, None, None] * 2, dtype="Float64"), {"n_finite": 4, "mean": 0.5, "max": 0.75}),
    (np.full(8, np.nan), {"n_finite": 0, "mean": None, "max": None}),
])
def test_doublet_summary_is_recorded_without_mutation(tmp_path, step, backend, probs, expected):
    adata = _adata()
    if probs is not None:
        adata.obs[schema.DOUBLET_PROB_KEY] = probs
    before = adata.obs.copy()
    kwargs = {"tf_names": ["g0"]} if step == "grn" else {"donor": "donor", "condition": "condition"}
    assert _meta(tmp_path, step, backend, adata, **kwargs).get("doublet_prob") == expected
    pd.testing.assert_frame_equal(adata.obs[before.columns], before)
