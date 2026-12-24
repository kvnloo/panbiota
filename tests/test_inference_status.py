"""`inference_status` and doublet-probability provenance recorded by the AnnData wrappers."""
import types
import warnings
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
    schema.write_h5ad(saved, tmp_path / "out.h5ad")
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


@pytest.mark.parametrize("pseudotime, component, expected", [
    (np.linspace(0, 1, 8), {"orientation_identifiable": True}, {"inference_status": "completed"}),
    (
        pd.array([0.0, 0.25, None, 0.5, 0.75, None, 1.0, 1.0], dtype="Float64"),
        {"orientation_identifiable": True},
        {"inference_status": "completed"},
    ),
    (
        np.linspace(0, 1, 8),
        {"orientation_identifiable": False},
        {"inference_status": "completed", "pseudotime_uncertainty": "rheon_orientation_unidentifiable"},
    ),
    (
        np.linspace(0, 1, 8),
        {"regime": "pure_cycle"},
        {"inference_status": "completed", "pseudotime_uncertainty": "rheon_no_oriented_trajectory"},
    ),
    (
        np.nan,
        {"regime": "pure_cycle"},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "rheon_no_oriented_trajectory"},
    ),
    (
        np.nan,
        {"orientation_identifiable": False},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "rheon_orientation_unidentifiable"},
    ),
    (
        0.5,
        {"orientation_identifiable": False},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "rheon_orientation_unidentifiable"},
    ),
    (
        np.nan,
        {},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "rheon_abstained"},
    ),
    (
        np.nan,
        {"regime": "acyclic"},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "pseudotime_constant_or_nan"},
    ),
    (
        pd.array([None] * 8, dtype="Float64"),
        {"regime": "acyclic"},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "pseudotime_constant_or_nan"},
    ),
    (
        pd.array([0.5, 0.5, None, None] * 2, dtype="Float64"),
        {"regime": "acyclic"},
        {"inference_status": "unavailable", "pseudotime_uncertainty": "pseudotime_constant_or_nan"},
    ),
])
def test_traj_status(tmp_path, pseudotime, component, expected):
    def fit_anndata(target, **_):
        target.obs["rheon_pseudotime"] = pseudotime
        target.uns["rheon"] = {"summary": {"abstained": not component, "components": {"0": component}}}
        return target, None

    meta = _meta(tmp_path, "traj", NS(fit_anndata=fit_anndata), _adata())
    assert meta == expected
    if "pseudotime_uncertainty" not in expected:
        assert "pseudotime_uncertainty" not in meta


@pytest.mark.parametrize("backend, status, n_sig", [
    (_da(n_draws_used=9), "completed", 0),
    (_da(n_draws_used=0), "unavailable", None),
    (_da("empty_latent"), "unavailable", None),
])
def test_da_status(tmp_path, backend, status, n_sig):
    meta = _meta(tmp_path, "da", backend, _adata(), donor="donor", condition="condition")
    assert (meta["inference_status"], meta["n_sig_cells"]) == (status, n_sig)


def test_live_da_one_vs_one_unavailable(tmp_path):
    pytest.importorskip("fulcrum")
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {"donor": ["d0"] * 40 + ["d1"] * 40, "condition": ["ctrl"] * 40 + ["stim"] * 40},
        index=[f"c{i}" for i in range(80)],
    )
    adata = ad.AnnData(np.ones((80, 3), dtype=np.float32), obs=obs)
    adata.obsm["X_panbiota"] = rng.normal(size=(80, 4)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*distinct stratified permutation.*", category=UserWarning)
        out, res = pb.da(
            adata,
            condition="condition",
            donor="donor",
            align="none",
            n_draws=32,
            seed=0,
            return_result=True,
        )
    assert res.n_draws_used == 0
    schema.write_h5ad(out, tmp_path / "da_1v1.h5ad")
    meta = schema.get_history(ad.read_h5ad(tmp_path / "da_1v1.h5ad"))[-1]["meta"]
    assert meta["inference_status"] == "unavailable"
    assert meta["n_sig_cells"] is None


@pytest.mark.parametrize("run_svgs, lr_pairs, status", [
    (True, None, "completed"),
    (False, [("g0", "g1")], "completed"),
    (False, None, "disabled"),
    (False, [], "disabled"),
])
def test_spatial_status(tmp_path, run_svgs, lr_pairs, status):
    def fit_anndata(target, **kwargs):
        target.obs["solstice_domain"] = "0"
        if kwargs.get("lr_pairs"):
            target.uns["solstice_ccc"] = pd.DataFrame({"p_val": [0.05], "q_val": [0.05]})

    solstice, io = types.ModuleType("solstice"), types.ModuleType("solstice.anndata_io")
    solstice.anndata_io, solstice.SOLSTICE = io, lambda **_: NS(fit_anndata=fit_anndata)
    io._is_raw_integer_counts = lambda X: False
    with mock.patch.dict("sys.modules", {"solstice": solstice, "solstice.anndata_io": io}):
        meta = _meta(tmp_path, "spatial", solstice, _adata(), run_svgs=run_svgs, lr_pairs=lr_pairs)
    assert meta == {"inference_status": status, "n_domains": 1}


@pytest.mark.parametrize("n_cells, n_transcripts, extra, status", [
    (8, 9, {"diagnostics": {"converged": True}}, "completed"),
    (0, 9, {"diagnostics": {"converged": True}}, "completed"),
    (8, 9, {"diagnostics": {"converged": False}}, "unavailable"),
    (8, 9, {"converged": False}, "unavailable"),
    (0, 0, {"diagnostics": {"converged": True}}, "unavailable"),
])
def test_segment_status(tmp_path, n_cells, n_transcripts, extra, status):
    res = NS(
        n_cells=n_cells,
        n_transcripts=n_transcripts,
        assigned_fraction=0,
        to_anndata=lambda *a, **k: _adata()[:n_cells].copy(),
        **extra,
    )
    backend = NS(load_transcripts=lambda *a, **k: dict.fromkeys(("x", "y", "gene_id")), segment=lambda *a, **k: res)
    meta = _meta(tmp_path, "segment", backend, "tx.csv")
    assert meta["inference_status"] == status
    assert meta["n_cells"] == n_cells


@pytest.mark.parametrize("step, backend", [("da", _da()), ("de", DE), ("grn", GRN)])
@pytest.mark.parametrize("probs, expected", [
    (None, None),
    (np.array([0.25, 0.75, np.nan, np.inf] * 2, dtype=np.float32), {"n_obs": 8, "n_finite": 4, "mean": 0.5, "max": 0.75}),
    (pd.array([0.25, 0.75, None, None] * 2, dtype="Float64"), {"n_obs": 8, "n_finite": 4, "mean": 0.5, "max": 0.75}),
    (np.full(8, np.nan), {"n_obs": 8, "n_finite": 0, "mean": None, "max": None}),
])
def test_doublet_summary_is_recorded_without_mutation(tmp_path, step, backend, probs, expected):
    adata = _adata()
    if probs is not None:
        adata.obs[schema.DOUBLET_PROB_KEY] = probs
    before = adata.obs.copy()
    kwargs = {"tf_names": ["g0"]} if step == "grn" else {"donor": "donor", "condition": "condition"}
    assert _meta(tmp_path, step, backend, adata, **kwargs).get("doublet_prob") == expected
    pd.testing.assert_frame_equal(adata.obs[before.columns], before)


def _flagged_traj(adata, identifiable):
    def fit_anndata(target, **_):
        target.obs["rheon_pseudotime"] = np.linspace(0, 1, target.n_obs)
        target.uns["rheon"] = {"summary": {"components": {"0": {"orientation_identifiable": identifiable}}}}
        return target, None

    with mock.patch("panbiota.sc.load_backend", return_value=(NS(fit_anndata=fit_anndata), pb.TOOLS_BY_KEY["traj"], "0")):
        return pb.traj(adata)


def _grn_pseudotime(adata, **kwargs):
    """(pseudotime handed to Nomos, warning messages)."""
    seen = {}

    def fit(target, pseudotime=None, **_):
        seen["pseudotime"] = pseudotime
        return GRN.fit()

    with mock.patch("panbiota.sc.load_backend", return_value=(NS(fit=fit), pb.TOOLS_BY_KEY["grn"], "0")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pb.grn(adata, tf_names=["g0"], **kwargs)
    return seen["pseudotime"], [str(w.message) for w in caught]


@pytest.mark.parametrize("reload", [False, True])
def test_grn_reads_orientation_flag_from_history_when_uns_rheon_is_missing(tmp_path, reload):
    adata = _flagged_traj(_adata(), identifiable=False)
    del adata.uns["rheon"]
    if reload:
        schema.write_h5ad(adata, tmp_path / "out.h5ad")
        adata = ad.read_h5ad(tmp_path / "out.h5ad")

    pseudotime, said = _grn_pseudotime(adata, use_pseudotime=True)

    assert pseudotime is None
    assert any("rheon_orientation_unidentifiable" in m for m in said)


def test_grn_uses_latest_traj_record_not_an_older_flag():
    adata = _flagged_traj(_flagged_traj(_adata(), identifiable=False), identifiable=True)
    del adata.uns["rheon"]

    pseudotime, said = _grn_pseudotime(adata, use_pseudotime=True)

    assert pseudotime == schema.PSEUDOTIME_KEY
    assert not any("rheon_" in m for m in said)


def test_grn_old_flag_does_not_block_a_user_pseudotime_column():
    adata = _flagged_traj(_adata(), identifiable=False)
    del adata.uns["rheon"]
    adata.obs["dpt_pseudotime"] = np.linspace(0, 1, adata.n_obs)

    pseudotime, said = _grn_pseudotime(adata, pseudotime="dpt_pseudotime")

    assert pseudotime == "dpt_pseudotime"
    assert not any("rheon_" in m for m in said)
