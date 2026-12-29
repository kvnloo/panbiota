"""Regression tests for multi-biopsy clinical API forwarding: pb.pp(sample_key=) and pb.de(block=)."""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema


# isocline 1.0.0 renamed the labels it reports for within-block and between-block contrasts.
_WITHIN = ("fixed_schur", "within")
_BETWEEN = ("random_intercept", "between")


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _recorded_block_modes(adata: ad.AnnData, path: Path) -> set[str]:
    """Return the block_mode recorded in the latest history entry, before and after an h5ad round trip."""
    schema.write_h5ad(adata, path)
    return {schema.get_history(a)[-1]["meta"]["block_mode"] for a in (adata, ad.read_h5ad(path))}


def _record_de_kwargs(real_de, calls: list[dict]):
    """Wrap an ``isocline.de`` so that each call's keyword arguments are appended to `calls`."""
    def de(target, **kwargs):
        calls.append(kwargs)
        return real_de(target, **kwargs)

    return de


def _make_multi_biopsy_adata(
    *,
    n_donors: int = 6,
    cells_per_biopsy: int = 30,
    n_genes: int = 40,
    de_fold: float = 2.5,
    n_de_genes: int = 6,
    seed: int = 42,
) -> ad.AnnData:
    """Create a synthetic paired Pre/Post multi-biopsy raw-count AnnData."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 2.0, size=n_genes) + 0.5
    rows = []
    obs_rows = []
    for di in range(n_donors):
        donor = f"P{di + 1}"
        resp = "R" if di < n_donors // 2 else "NR"
        d_eff = np.exp(rng.normal(0.0, 0.35, size=n_genes))
        for tp in ("Pre", "Post"):
            mu = base * d_eff
            if tp == "Post" and de_fold != 1.0:
                mu = mu.copy()
                mu[:n_de_genes] *= de_fold
            # Slight per-biopsy depth/capture shift so distinct capture channels differ cleanly.
            depth_scale = 1.0 if tp == "Pre" else (1.4 if di % 2 == 0 else 0.8)
            counts = rng.poisson(mu * depth_scale, size=(cells_per_biopsy, n_genes))
            rows.append(counts)
            biopsy = f"{donor}_{tp}"
            obs_rows.extend((donor, biopsy, tp, resp) for _ in range(cells_per_biopsy))

    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    obs = pd.DataFrame(
        obs_rows,
        columns=["donor", "biopsy_sample", "timepoint", "response"],
        index=[f"c{i}" for i in range(X.shape[0])],
    )
    obs["timepoint"] = pd.Categorical(obs["timepoint"], categories=["Pre", "Post"])
    obs["response"] = pd.Categorical(obs["response"], categories=["NR", "R"])
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]))
    adata.layers["counts"] = X.copy()
    return adata


def _make_fake_meniscus(captured: dict, *, support_sample_key: bool = True) -> SimpleNamespace:
    def _populate(target, kwargs):
        captured.clear()
        captured.update(kwargs)
        n = target.n_obs
        target.obsm["X_meniscus"] = np.ones((n, 3), dtype=np.float32)
        target.layers["meniscus_clean"] = target.layers[kwargs["layer"]].copy()
        target.obs["meniscus_doublet_prob"] = np.zeros(n, dtype=np.float32)
        target.obs["meniscus_ambient_fraction"] = np.full(n, 0.02, dtype=np.float32)
        target.uns["meniscus"] = {"K_star": 3, "K_raw": 3, "has_latent_structure": True}
        return target

    if support_sample_key:
        class FakeMeniscus:
            def __init__(self, device="auto", seed=0):
                self.device = device
                self.seed = seed

            def fit_transform(
                self,
                target,
                batch_key=None,
                sample_key=None,
                batch_idx=None,
                layer=None,
                empty_profile=None,
                empty_adata=None,
                copy=False,
            ):
                return _populate(
                    target,
                    dict(
                        batch_key=batch_key,
                        sample_key=sample_key,
                        batch_idx=batch_idx,
                        layer=layer,
                        empty_profile=empty_profile,
                        empty_adata=empty_adata,
                        copy=copy,
                    ),
                )
    else:
        class FakeMeniscus:
            def __init__(self, device="auto", seed=0):
                self.device = device
                self.seed = seed

            def fit_transform(
                self,
                target,
                batch_key=None,
                batch_idx=None,
                layer=None,
                empty_profile=None,
                empty_adata=None,
                copy=False,
            ):
                return _populate(
                    target,
                    dict(
                        batch_key=batch_key,
                        batch_idx=batch_idx,
                        layer=layer,
                        empty_profile=empty_profile,
                        empty_adata=empty_adata,
                        copy=copy,
                    ),
                )

    return SimpleNamespace(Meniscus=FakeMeniscus)


def _make_fake_isocline(captured: dict, *, support_block: bool = True, block_mode: str = "fixed_schur") -> SimpleNamespace:
    def _build_res(target, kwargs):
        captured.clear()
        captured.update(kwargs)
        tbl = pd.DataFrame({
            "gene": list(target.var_names),
            "log2fc": np.zeros(target.n_vars),
            "se": np.full(target.n_vars, 0.2),
            "pval": np.full(target.n_vars, 0.01),
            "padj": np.full(target.n_vars, 0.02),
        })
        return SimpleNamespace(
            table=tbl,
            diagnostics={
                "mode": "continuous_manifold",
                "block_mode": block_mode if kwargs.get("block") is not None else "none",
                "basis_used": kwargs.get("basis") or "within_donor_pca",
                "d0_global": 5.0,
            },
        )

    if support_block:
        def de(
            target,
            donor_key,
            formula,
            contrast,
            basis="auto",
            strata_key=None,
            layer=None,
            donor_metadata=None,
            block=None,
            compute_stratum_shrink=False,
            backend="auto",
        ):
            return _build_res(
                target,
                dict(
                    donor_key=donor_key,
                    formula=formula,
                    contrast=contrast,
                    basis=basis,
                    strata_key=strata_key,
                    layer=layer,
                    donor_metadata=donor_metadata,
                    block=block,
                    compute_stratum_shrink=compute_stratum_shrink,
                    backend=backend,
                ),
            )
    else:
        def de(
            target,
            donor_key,
            formula,
            contrast,
            basis="auto",
            strata_key=None,
            layer=None,
            donor_metadata=None,
            compute_stratum_shrink=False,
            backend="auto",
        ):
            return _build_res(
                target,
                dict(
                    donor_key=donor_key,
                    formula=formula,
                    contrast=contrast,
                    basis=basis,
                    strata_key=strata_key,
                    layer=layer,
                    donor_metadata=donor_metadata,
                    compute_stratum_shrink=compute_stratum_shrink,
                    backend=backend,
                ),
            )

    return SimpleNamespace(de=de)


def test_pp_forwards_sample_key_and_records_provenance(tmp_path: Path):
    adata = _make_multi_biopsy_adata(n_donors=2, cells_per_biopsy=6, n_genes=4)
    del adata.layers["counts"]
    captured: dict = {}
    fake = _make_fake_meniscus(captured, support_sample_key=True)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["pp"], "0.8.3")):
        out = pb.pp(adata, batch_key="donor", sample_key="biopsy_sample", copy=True)

    assert captured["batch_key"] == "donor"
    assert captured["sample_key"] == "biopsy_sample"
    h = schema.get_history(out)[-1]
    assert h["inputs"]["batch_key"] == "donor"
    assert h["inputs"]["sample_key"] == "biopsy_sample"

    p_h5 = tmp_path / "pp_sample_key.h5ad"
    schema.write_h5ad(out, p_h5)
    reloaded = ad.read_h5ad(p_h5)
    assert schema.get_history(reloaded)[-1]["inputs"]["sample_key"] == "biopsy_sample"


def test_pp_sample_key_backward_compat_missing_column_and_legacy_backend(tmp_path: Path):
    adata = _make_multi_biopsy_adata(n_donors=2, cells_per_biopsy=6, n_genes=4)
    del adata.layers["counts"]
    captured: dict = {}
    fake_legacy = _make_fake_meniscus(captured, support_sample_key=False)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_legacy, pb.TOOLS_BY_KEY["pp"], "0.7.0")):
        # sample_key=None stays backward-compatible with legacy backends lacking sample_key.
        out = pb.pp(adata, batch_key="donor", sample_key=None, copy=True)
        assert "sample_key" not in captured
        assert schema.get_history(out)[-1]["inputs"]["sample_key"] is None

        p_h5 = tmp_path / "pp_none.h5ad"
        schema.write_h5ad(out, p_h5)
        reloaded = ad.read_h5ad(p_h5)
        assert schema.get_history(reloaded)[-1]["inputs"]["sample_key"] is None

        # Explicit sample_key fails loudly rather than silently pooling biopsies.
        raw_legacy = adata.copy()
        with pytest.raises(TypeError, match="does not support `sample_key`"):
            pb.pp(raw_legacy, batch_key="donor", sample_key="biopsy_sample", copy=False)
        assert "counts" not in raw_legacy.layers

    # Missing column fails fast before mutating adata or invoking Meniscus.fit_transform.
    captured_missing: dict = {}
    fake_modern = _make_fake_meniscus(captured_missing, support_sample_key=True)
    raw = adata.copy()
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_modern, pb.TOOLS_BY_KEY["pp"], "0.8.3")):
        with pytest.raises(KeyError, match="missing_sample"):
            pb.pp(raw, batch_key="donor", sample_key="missing_sample", copy=False)
    assert "counts" not in raw.layers
    assert captured_missing == {}


@pytest.mark.parametrize("block_mode", _WITHIN + _BETWEEN)
def test_de_forwards_block_and_records_provenance(tmp_path: Path, block_mode: str):
    adata = _make_multi_biopsy_adata(n_donors=4, cells_per_biopsy=6, n_genes=4)
    captured: dict = {}
    fake = _make_fake_isocline(captured, support_block=True, block_mode=block_mode)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["de"], "0.3.3")):
        # 1. Explicit formula with biopsy-level donor_key and patient block.
        out = pb.de(
            adata,
            donor_key="biopsy_sample",
            formula="~ timepoint + donor",
            contrast="timepoint[T.Post]",
            block="donor",
            copy=True,
        )
        assert captured["donor_key"] == "biopsy_sample"
        assert captured["formula"] == "~ timepoint + donor"
        assert captured["contrast"] == "timepoint[T.Post]"
        assert captured["block"] == "donor"
        h = schema.get_history(out)[-1]
        assert h["inputs"]["block"] == "donor"
        assert h["meta"]["block_mode"] == block_mode

        p_h5 = tmp_path / "de_block.h5ad"
        schema.write_h5ad(out, p_h5)
        reloaded = ad.read_h5ad(p_h5)
        h_r = schema.get_history(reloaded)[-1]
        assert h_r["inputs"]["block"] == "donor"
        assert h_r["meta"]["block_mode"] == block_mode

        # 2. Auto-generated formula with biopsy-level donor_key + condition + block.
        pb.de(adata, donor_key="biopsy_sample", condition="timepoint", block="donor", copy=True)
        assert captured["donor_key"] == "biopsy_sample"
        assert captured["formula"] == "~ timepoint"
        assert captured["contrast"] == "timepoint"
        assert captured["block"] == "donor"

        # 3. Auto-paired design rewriting donor -> panbiota_sample also forwards block.
        pb.de(adata, donor="donor", condition="timepoint", block="donor", copy=True)
        assert captured["donor_key"] == "panbiota_sample"
        assert captured["formula"] == "~ timepoint + donor"
        assert captured["contrast"] == "timepoint"
        assert captured["block"] == "donor"

        # 4. External donor_metadata carrying block column absent from adata.obs.
        biopsies = sorted(adata.obs["biopsy_sample"].unique())
        dmeta = pd.DataFrame(
            {
                "patient_block": [b.split("_")[0] for b in biopsies],
                "tp_meta": [b.split("_")[1] for b in biopsies],
            },
            index=biopsies,
        )
        pb.de(
            adata,
            donor_key="biopsy_sample",
            condition="tp_meta",
            donor_metadata=dmeta,
            block="patient_block",
            copy=True,
        )
        assert captured["block"] == "patient_block"


def test_de_block_backward_compat_missing_column_and_legacy_backend(tmp_path: Path):
    adata = _make_multi_biopsy_adata(n_donors=4, cells_per_biopsy=6, n_genes=4)
    captured: dict = {}
    fake_legacy = _make_fake_isocline(captured, support_block=False)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_legacy, pb.TOOLS_BY_KEY["de"], "0.2.1")):
        # block=None stays backward-compatible with legacy backends lacking block.
        out = pb.de(
            adata,
            donor_key="biopsy_sample",
            formula="~ timepoint + donor",
            contrast="timepoint[T.Post]",
            block=None,
            copy=True,
        )
        assert "block" not in captured
        assert schema.get_history(out)[-1]["inputs"]["block"] is None

        p_h5 = tmp_path / "de_none.h5ad"
        schema.write_h5ad(out, p_h5)
        reloaded = ad.read_h5ad(p_h5)
        assert schema.get_history(reloaded)[-1]["inputs"]["block"] is None

        # Explicit block fails loudly rather than silently dropping the blocking variable.
        with pytest.raises(TypeError, match="does not support `block`"):
            pb.de(
                adata,
                donor_key="biopsy_sample",
                formula="~ timepoint + donor",
                contrast="timepoint[T.Post]",
                block="donor",
                copy=False,
            )
        assert "panbiota_de" not in adata.uns

    # Missing block column in adata.obs or donor_metadata fails before invoking isocline.de.
    captured_missing: dict = {}
    fake_modern = _make_fake_isocline(captured_missing, support_block=True)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_modern, pb.TOOLS_BY_KEY["de"], "0.3.3")):
        with pytest.raises(ValueError, match="missing_block"):
            pb.de(adata, donor_key="biopsy_sample", condition="timepoint", block="missing_block", copy=False)
        assert captured_missing == {}
        assert "panbiota_de" not in adata.uns

        # Auto-paired path must also fail before creating panbiota_sample.
        with pytest.raises(ValueError, match="missing_block"):
            pb.de(adata, donor="donor", condition="timepoint", block="missing_block", copy=False)
        assert "panbiota_sample" not in adata.obs.columns
        assert captured_missing == {}

        biopsies = sorted(adata.obs["biopsy_sample"].unique())
        dmeta = pd.DataFrame({"tp_meta": [b.split("_")[1] for b in biopsies]}, index=biopsies)
        with pytest.raises(ValueError, match="missing_meta_block"):
            pb.de(
                adata,
                donor_key="biopsy_sample",
                condition="tp_meta",
                donor_metadata=dmeta,
                block="missing_meta_block",
                copy=False,
            )
        assert captured_missing == {}


@pytest.mark.parametrize("passed", [{}, {"compute_stratum_shrink": None}])
def test_de_omits_compute_stratum_shrink_by_default(passed: dict):
    adata = _make_multi_biopsy_adata(n_donors=4, cells_per_biopsy=6, n_genes=4)
    calls: list[dict] = []
    fake = SimpleNamespace(de=_record_de_kwargs(_make_fake_isocline({}).de, calls))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["de"], "1.0.0")):
        pb.de(adata, donor_key="biopsy_sample", condition="timepoint", copy=True, **passed)
    assert len(calls) == 1
    assert "compute_stratum_shrink" not in calls[0]


@pytest.mark.parametrize("value", [False, True])
def test_de_forwards_explicit_compute_stratum_shrink(value: bool):
    adata = _make_multi_biopsy_adata(n_donors=4, cells_per_biopsy=6, n_genes=4)
    calls: list[dict] = []
    fake = SimpleNamespace(de=_record_de_kwargs(_make_fake_isocline({}).de, calls))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["de"], "1.0.0")):
        pb.de(adata, donor_key="biopsy_sample", condition="timepoint", compute_stratum_shrink=value, copy=True)
    assert [c["compute_stratum_shrink"] for c in calls] == [value]


@pytest.mark.skipif(not _has("meniscus"), reason="meniscus-sc not installed")
def test_live_pp_sample_key_matches_direct_meniscus_and_separates_biopsies():
    import meniscus

    adata = _make_multi_biopsy_adata(n_donors=2, cells_per_biopsy=30, n_genes=30, seed=7)
    out_pb, model_pb = pb.pp(
        adata,
        batch_key="donor",
        sample_key="biopsy_sample",
        device="cpu",
        seed=0,
        copy=True,
        return_model=True,
    )
    direct = adata.copy()
    model_dir = meniscus.Meniscus(device="cpu", seed=0)
    model_dir.fit_transform(
        direct,
        batch_key="donor",
        sample_key="biopsy_sample",
        layer="counts",
        copy=False,
    )

    assert model_pb.sample_key_ == "biopsy_sample"
    assert len(out_pb.uns["meniscus"]["phi_b"]) == 2
    assert len(out_pb.uns["meniscus"]["phi_s"]) == 4
    np.testing.assert_allclose(out_pb.obsm["X_panbiota"], direct.obsm["X_meniscus"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        out_pb.obs["panbiota_doublet_prob"].to_numpy(),
        direct.obs["meniscus_doublet_prob"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        out_pb.obs["panbiota_ambient_fraction"].to_numpy(),
        direct.obs["meniscus_ambient_fraction"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(out_pb.uns["meniscus"]["phi_s"], direct.uns["meniscus"]["phi_s"], atol=0.0, rtol=0.0)

    # Backward compatibility: sample_key=None pools by batch_key (2 samples == 2 donors).
    out_none = pb.pp(adata, batch_key="donor", device="cpu", seed=0, copy=True)
    direct_none = adata.copy()
    meniscus.Meniscus(device="cpu", seed=0).fit_transform(direct_none, batch_key="donor", layer="counts", copy=False)
    assert len(out_none.uns["meniscus"]["phi_s"]) == 2
    np.testing.assert_allclose(out_none.obsm["X_panbiota"], direct_none.obsm["X_meniscus"], atol=0.0, rtol=0.0)

    # Single-batch multi-sample: batch_key=None with sample_key keeps 1 batch and 4 samples.
    out_no_batch = pb.pp(adata, batch_key=None, sample_key="biopsy_sample", device="cpu", seed=0, copy=True)
    direct_no_batch = adata.copy()
    meniscus.Meniscus(device="cpu", seed=0).fit_transform(
        direct_no_batch, batch_key=None, sample_key="biopsy_sample", layer="counts", copy=False
    )
    assert len(out_no_batch.uns["meniscus"]["phi_b"]) == 1
    assert len(out_no_batch.uns["meniscus"]["phi_s"]) == 4
    np.testing.assert_allclose(out_no_batch.obsm["X_panbiota"], direct_no_batch.obsm["X_meniscus"], atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _has("isocline"), reason="isocline not installed")
def test_live_de_block_matches_direct_isocline_paired_and_random_intercept(tmp_path: Path):
    import isocline

    adata = _make_multi_biopsy_adata(n_donors=6, cells_per_biopsy=30, n_genes=40, de_fold=2.5, n_de_genes=6, seed=42)

    # 1. Within-block fixed-effect block-Schur paired design: exact parity with direct isocline.de.
    out_pb, res_pb = pb.de(
        adata,
        donor_key="biopsy_sample",
        formula="~ timepoint + donor",
        contrast="timepoint[T.Post]",
        block="donor",
        backend="auto",
        copy=True,
        return_result=True,
    )
    res_dir = isocline.de(
        adata.copy(),
        donor_key="biopsy_sample",
        formula="~ timepoint + donor",
        contrast="timepoint[T.Post]",
        basis="within_donor_pca",
        layer="counts",
        block="donor",
        backend="auto",
    )
    assert res_dir.diagnostics["block_mode"] in _WITHIN
    assert res_pb.diagnostics["block_mode"] == res_dir.diagnostics["block_mode"]
    pd.testing.assert_frame_equal(res_pb.table, res_dir.table)
    h = schema.get_history(out_pb)[-1]
    assert h["inputs"]["block"] == "donor"
    assert _recorded_block_modes(out_pb, tmp_path / "paired.h5ad") == {res_dir.diagnostics["block_mode"]}
    # Non-vacuous positive control: planted Post-vs-Pre genes must be detected.
    planted = {f"G{j}" for j in range(6)}
    called = set(res_pb.table.loc[res_pb.table["padj"] < 0.05, "gene"])
    assert len(planted & called) >= 4

    # 2. Auto-paired design (donor -> panbiota_sample) with block="donor" matches the biopsy_sample design.
    _, res_auto = pb.de(
        adata,
        donor="donor",
        condition="timepoint",
        block="donor",
        backend="auto",
        copy=True,
        return_result=True,
    )
    assert res_auto.diagnostics["block_mode"] == res_dir.diagnostics["block_mode"]
    np.testing.assert_allclose(
        res_auto.table["log2fc"].to_numpy(), res_dir.table["log2fc"].to_numpy(), atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(
        res_auto.table["pval"].to_numpy(), res_dir.table["pval"].to_numpy(), atol=1e-10, rtol=1e-10
    )

    # 3. Between-block repeated-measures random-intercept GLS matches direct isocline.de.
    out_re, res_re_pb = pb.de(
        adata,
        donor_key="biopsy_sample",
        condition="response",
        block="donor",
        backend="auto",
        copy=True,
        return_result=True,
    )
    res_re_dir = isocline.de(
        adata.copy(),
        donor_key="biopsy_sample",
        formula="~ response",
        contrast="response",
        basis="within_donor_pca",
        layer="counts",
        block="donor",
        backend="auto",
    )
    assert res_re_dir.diagnostics["block_mode"] in _BETWEEN
    assert res_re_pb.diagnostics["block_mode"] == res_re_dir.diagnostics["block_mode"]
    assert _recorded_block_modes(out_re, tmp_path / "between.h5ad") == {res_re_dir.diagnostics["block_mode"]}
    pd.testing.assert_frame_equal(res_re_pb.table, res_re_dir.table)

    # 4. Backward compatibility: block=None matches direct isocline.de(..., block=None).
    out_none, res_none = pb.de(
        adata,
        donor_key="biopsy_sample",
        formula="~ timepoint + donor",
        contrast="timepoint[T.Post]",
        block=None,
        backend="auto",
        copy=True,
        return_result=True,
    )
    res_none_dir = isocline.de(
        adata.copy(),
        donor_key="biopsy_sample",
        formula="~ timepoint + donor",
        contrast="timepoint[T.Post]",
        basis="within_donor_pca",
        layer="counts",
        block=None,
        backend="auto",
    )
    assert res_none.diagnostics["block_mode"] == "none"
    assert schema.get_history(out_none)[-1]["inputs"]["block"] is None
    pd.testing.assert_frame_equal(res_none.table, res_none_dir.table)

    # 5. External donor_metadata supplying block column absent from adata.obs.
    biopsies = sorted(adata.obs["biopsy_sample"].unique())
    dmeta = pd.DataFrame(
        {
            "patient_block": [b.split("_")[0] for b in biopsies],
            "tp_meta": pd.Categorical([b.split("_")[1] for b in biopsies], categories=["Pre", "Post"]),
        },
        index=biopsies,
    )
    _, res_meta = pb.de(
        adata,
        donor_key="biopsy_sample",
        formula="~ tp_meta",
        contrast="tp_meta[T.Post]",
        donor_metadata=dmeta,
        block="patient_block",
        backend="auto",
        copy=True,
        return_result=True,
    )
    assert res_meta.diagnostics["block_mode"] == res_dir.diagnostics["block_mode"]
    np.testing.assert_allclose(
        res_meta.table["log2fc"].to_numpy(), res_dir.table["log2fc"].to_numpy(), atol=1e-10, rtol=1e-10
    )

    # 6. Block varying within donor_key is rejected by Isocline.
    with pytest.raises(ValueError, match="varies within donor_key"):
        pb.de(
            adata,
            donor_key="donor",
            condition="response",
            block="biopsy_sample",
            backend="auto",
            copy=True,
        )

    # 7. One sample per block safely leaves block_mode="none".
    _, res_one_per_blk = pb.de(
        adata,
        donor_key="donor",
        condition="response",
        block="donor",
        backend="auto",
        copy=True,
        return_result=True,
    )
    assert res_one_per_blk.diagnostics["block_mode"] == "none"


@pytest.mark.skipif(not _has("isocline"), reason="isocline not installed")
def test_live_de_default_raises_no_deprecation_warning(monkeypatch):
    import isocline

    adata = _make_multi_biopsy_adata()
    calls: list[dict] = []
    monkeypatch.setattr(isocline, "de", _record_de_kwargs(isocline.de, calls))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        pb.de(adata, donor="donor", condition="timepoint", backend="cpu", copy=True)
    assert len(calls) == 1
    assert "compute_stratum_shrink" not in calls[0]


@pytest.mark.skipif(
    not all(_has(m) for m in ("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline")),
    reason="Live scRNA backends (including isocline) not installed",
)
def test_live_run_scrna_raises_no_deprecation_warning(monkeypatch):
    import isocline

    adata = _make_multi_biopsy_adata()
    calls: list[dict] = []
    monkeypatch.setattr(isocline, "de", _record_de_kwargs(isocline.de, calls))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = pb.run_scrna(adata, condition="timepoint", donor="donor", device="cpu", copy=True)
    assert "panbiota_de" in out.uns
    assert len(calls) == 1
    assert "compute_stratum_shrink" not in calls[0]


@pytest.mark.skipif(not _has("isocline"), reason="isocline not installed")
@pytest.mark.parametrize("value", [False, True])
def test_live_de_explicit_compute_stratum_shrink_matches_direct_isocline(value: bool):
    import isocline

    adata = _make_multi_biopsy_adata()
    design = dict(donor_key="biopsy_sample", formula="~ timepoint + donor", contrast="timepoint[T.Post]")
    # isocline>=1.0 deprecates the argument, so an explicit value must warn exactly as a direct call does.
    with warnings.catch_warnings(record=True) as direct_warnings:
        warnings.simplefilter("always")
        res_dir = isocline.de(
            adata.copy(),
            basis="within_donor_pca",
            layer="counts",
            compute_stratum_shrink=value,
            backend="auto",
            **design,
        )
    with warnings.catch_warnings(record=True) as pb_warnings:
        warnings.simplefilter("always")
        _, res_pb = pb.de(
            adata, compute_stratum_shrink=value, backend="auto", copy=True, return_result=True, **design
        )

    def deprecations(caught):
        return [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]

    assert deprecations(pb_warnings) == deprecations(direct_warnings)
    pd.testing.assert_frame_equal(res_pb.table, res_dir.table)
    assert (res_pb.stratum_log2fc_shrunk is None) == (res_dir.stratum_log2fc_shrunk is None)
    if res_dir.stratum_log2fc_shrunk is not None:
        pd.testing.assert_frame_equal(res_pb.stratum_log2fc_shrunk, res_dir.stratum_log2fc_shrunk)
