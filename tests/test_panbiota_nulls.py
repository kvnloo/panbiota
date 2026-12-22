"""End-to-end 5-class null and invariance test suite for PANBIOTA workflows.

Covers the five mandatory null/invariance classes across PANBIOTA's integrated pipelines:
  Class 1: Depth-preserving count nulls (and between-group depth shifts)
  Class 2: Input-order (row/column) permutation invariance
  Class 3: Multi-seed stability across >= 5 seeds
  Class 4: Role-swap symmetry on null pairs tested in both orders
  Class 5: Structureless inputs at >= 3 constant-density sizes per workflow

Also covers schema drift: nullable dtypes, duplicate names, and read strand/mate order.
"""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _make_homogeneous_scrna_null(n_cells: int, n_genes: int = 80, seed: int = 0) -> ad.AnnData:
    """Structureless IID Poisson count matrix with random donor/condition labels."""
    rng = np.random.default_rng(seed)
    n_donors = 6
    donors = [f"D{i % n_donors}" for i in range(n_cells)]
    conds = ["ctrl" if (i % n_donors) < 3 else "stim" for i in range(n_cells)]
    X = sp.csr_matrix(rng.poisson(3.0, size=(n_cells, n_genes)).astype(np.float32))
    return ad.AnnData(
        X=X,
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )


def _make_homogeneous_spatial_null(n_side: int, n_genes: int = 60, seed: int = 0) -> ad.AnnData:
    """Structureless uniform-grid IID Poisson spatial matrix."""
    rng = np.random.default_rng(seed)
    n_spots = n_side * n_side
    coords = np.indices((n_side, n_side)).reshape(2, n_spots).T.astype(np.float64)
    X = sp.csr_matrix(rng.poisson(4.0, size=(n_spots, n_genes)).astype(np.float32))
    a = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"s{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    a.obsm["spatial"] = coords
    return a


def _make_homogeneous_atac_null(n_cells: int, n_tiles: int = 160, seed: int = 0) -> ad.AnnData:
    """Structureless IID Poisson scATAC tile matrix."""
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(rng.poisson(0.25, size=(n_cells, n_tiles)).astype(np.float32))
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * n_tiles,
            "start": [i * 500 for i in range(n_tiles)],
            "width": [500] * n_tiles,
        },
        index=[f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(n_tiles)],
    )
    return ad.AnnData(X=X, obs=pd.DataFrame(index=[f"a{i}" for i in range(n_cells)]), var=var)


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "nomos"),
    reason="Full scRNA backends not installed",
)
def test_null_class1_depth_preserving_poisson_scrna():
    """Class 1: Depth-preserving Poisson redraw (wide realistic library sizes) yields zero false discoveries."""
    rng = np.random.default_rng(101)
    n_cells, n_genes = 300, 100
    totals = rng.lognormal(mean=np.log(600.0), sigma=0.55, size=n_cells)
    shares = rng.gamma(shape=1.5, scale=1.0, size=n_genes)
    shares /= shares.sum()
    X = sp.csr_matrix(rng.poisson(totals[:, None] * shares[None, :]).astype(np.float32))
    donors = [f"D{i % 6}" for i in range(n_cells)]
    conds = ["ctrl" if (i % 6) < 3 else "stim" for i in range(n_cells)]
    a = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    out = pb.run_scrna(
        a,
        condition="condition",
        donor="donor",
        tfs=[f"G{j}" for j in range(6)],
        run_grn=True,
        device="cpu",
        seed=0,
    )
    assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
    assert out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True or int(out.obs[schema.DA_SIG_KEY].sum()) == 0
    assert int((out.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0
    hist_by_step = {h["step"]: h for h in schema.get_history(out)}
    grn_edges = hist_by_step["grn"]["meta"]["n_selected_edges"]
    assert grn_edges is None or int(grn_edges) == 0


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "fulcrum", "isocline"),
    reason="scRNA backends not installed",
)
@pytest.mark.parametrize("axis", ["cells", "genes"])
def test_null_class2_order_invariance_scrna(axis):
    """Class 2: Shuffling cells or genes produces consistent end-to-end DA/DE/cluster results."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(42)
    n_cells, n_genes = 240, 60
    base = rng.gamma(1.6, 1.0, size=(2, n_genes))
    base[0, :15] += 8.0
    base[1, 15:30] += 8.0
    rows, donors, conds = [], [], []
    for d in range(6):
        cond = "ctrl" if d < 3 else "stim"
        probs = [0.7, 0.3] if cond == "ctrl" else [0.3, 0.7]
        for ct in rng.choice(2, size=40, p=probs):
            rt = base[ct].copy()
            if cond == "stim":
                rt[40:48] *= 2.5
            rows.append(rng.poisson(rt))
            donors.append(f"D{d}")
            conds.append(cond)
    a = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    perm = np.random.default_rng(7).permutation(n_cells if axis == "cells" else n_genes)
    a_shuf = a[perm].copy() if axis == "cells" else a[:, perm].copy()

    o1 = pb.run_scrna(a, condition="condition", donor="donor", run_traj=False, device="cpu", seed=0, copy=True)
    o2 = pb.run_scrna(a_shuf, condition="condition", donor="donor", run_traj=False, device="cpu", seed=0, copy=True)

    c1 = o1.obs[schema.CLUSTER_KEY].astype(str)
    c2 = o2.obs[schema.CLUSTER_KEY].reindex(o1.obs_names).astype(str)
    assert adjusted_rand_score(c1, c2) >= 0.95

    de1 = set(o1.uns[schema.DE_UNS_KEY].loc[o1.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"])
    de2 = set(o2.uns[schema.DE_UNS_KEY].loc[o2.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"])
    assert len(de1 ^ de2) <= 2

    status1, status2 = (
        {h["step"]: h.get("meta", {}).get("inference_status") for h in schema.get_history(o)} for o in (o1, o2)
    )
    assert status1 == status2
    assert status1["da"] == status1["de"] == "completed"


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "fulcrum", "isocline"),
    reason="scRNA backends not installed",
)
def test_null_class3_five_seed_stability_scrna():
    """Class 3: Cluster and DE calls remain stable across 5 independent random seeds."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(77)
    n_genes = 60
    base = rng.gamma(1.6, 1.0, size=(2, n_genes))
    base[0, :15] += 9.0
    base[1, 15:30] += 9.0
    rows, donors, conds = [], [], []
    for d in range(6):
        cond = "ctrl" if d < 3 else "stim"
        for ct in rng.choice(2, size=40):
            rt = base[ct].copy()
            if cond == "stim":
                rt[40:48] *= 2.8
            rows.append(rng.poisson(rt))
            donors.append(f"D{d}")
            conds.append(cond)
    a = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(len(rows))]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    clusters = []
    de_sets = []
    for s in range(5):
        out = pb.run_scrna(a, condition="condition", donor="donor", run_traj=False, device="cpu", seed=s, copy=True)
        clusters.append(out.obs[schema.CLUSTER_KEY].astype(str).to_numpy())
        de_sets.append(set(out.uns[schema.DE_UNS_KEY].loc[out.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"]))

    min_ari = min(adjusted_rand_score(clusters[0], c) for c in clusters[1:])
    assert min_ari >= 0.95
    union_de = set().union(*de_sets)
    inter_de = set.intersection(*de_sets)
    flip_share = len(union_de - inter_de) / max(1, len(union_de))
    assert flip_share <= 0.15


@pytest.mark.skipif(
    not _has("meniscus", "fulcrum", "isocline"),
    reason="scRNA DA/DE backends not installed",
)
def test_null_class4_role_swap_symmetry_da_and_de():
    """Class 4: Swapping case/control labels on a null dataset yields zero false calls in both orders."""
    a = _make_homogeneous_scrna_null(240, n_genes=60, seed=31)
    pb.pp(a, device="cpu", seed=0)

    a_swap = a.copy()
    a_swap.obs["condition"] = np.where(a_swap.obs["condition"] == "ctrl", "stim", "ctrl")

    for obj in (a, a_swap):
        pb.da(obj, condition="condition", donor="donor", device="cpu", seed=0)
        pb.de(obj, condition="condition", donor="donor", backend="cpu")
        assert int(obj.obs[schema.DA_SIG_KEY].sum()) == 0
        assert int((obj.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "solstice", "intaglio"),
    reason="Full single-cell/spatial/ATAC backends not installed",
)
def test_null_class5_structureless_three_sizes():
    """Class 5: Structureless IID Poisson inputs across 3 sizes produce no fabricated structure."""
    for n_cells in (180, 600, 1800):
        a = _make_homogeneous_scrna_null(n_cells, n_genes=60, seed=n_cells)
        out = pb.run_scrna(a, condition="condition", donor="donor", device="cpu", seed=0)
        assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
        assert out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True or int(out.obs[schema.DA_SIG_KEY].sum()) == 0
        assert int((out.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0

    for n_side in (8, 14, 24):
        sp_a = _make_homogeneous_spatial_null(n_side, n_genes=50, seed=n_side)
        sp_out = pb.run_spatial(sp_a, device="cpu", seed=0)
        assert int(sp_out.obs[schema.SPATIAL_DOMAIN_KEY].nunique()) == 1
        assert int(sp_out.var["solstice_svg_qval"].lt(0.05).sum()) == 0

    for n_cells in (120, 400, 1200):
        at_a = _make_homogeneous_atac_null(n_cells, n_tiles=120, seed=n_cells)
        with pytest.warns(UserWarning, match="0-dimensional"):
            at_out = pb.run_atac(at_a, device="cpu", seed=0)
        assert at_out.obsm[schema.LATENT_KEY].shape == (n_cells, 0)
        assert at_out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True


def _paired_nullable(n_cells: int = 240) -> ad.AnnData:
    """Paired design held in nullable columns, two of them with missing values."""
    a = _make_homogeneous_scrna_null(n_cells, n_genes=40)
    i = np.arange(n_cells)
    a.obs["donor"] = pd.array(i % 6, dtype="Int64")
    a.obs["condition"] = pd.array(i // 6 % 2 == 1, dtype="boolean")
    a.obs["age"] = pd.array([None, *i[1:]], dtype="Int64")
    a.obs["smoker"] = pd.array([None, *(i[1:] % 2 == 1)], dtype="boolean")
    latent = np.random.default_rng(1).normal(size=(n_cells, 6)) + 2.0 * (i // 6 % 2)[:, None]
    a.obsm[schema.LATENT_KEY] = latent.astype(np.float32)  # Shifted by condition so the DA field is nonzero.
    return a


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_write_h5ad_round_trips_nullable_columns(tmp_path, axis):
    columns = {
        "Float64": pd.array([0.5, None, 2.0, 0.5], dtype="Float64"),
        "Int64": pd.array([1, None, 2, 1], dtype="Int64"),
        "boolean": pd.array([True, None, False, True], dtype="boolean"),
    }
    if hasattr(getattr(ad, "settings", None), "allow_write_nullable_strings"):  # anndata >= 0.11
        columns["string"] = pd.array(["a", None, "b", "a"], dtype="string")
        columns["category"] = pd.Categorical(columns["string"])
    a = ad.AnnData(np.ones((4, 4), dtype=np.float32))
    for name, values in columns.items():
        getattr(a, axis)[name] = values
    view = a[:, :]
    for i, obj in enumerate((view, a)):
        schema.write_h5ad(obj, tmp_path / f"{i}.h5ad")
        back = getattr(ad.read_h5ad(tmp_path / f"{i}.h5ad"), axis)
        assert back["Float64"].dtype == np.float64
        for name, values in columns.items():
            assert back[name].isna().tolist() == [False, True, False, False]
            assert back[name].dropna().tolist() == pd.Series(values).dropna().tolist()
    assert view.is_view
    assert isinstance(getattr(a, axis)["Float64"].dtype, pd.Float64Dtype)


@pytest.mark.parametrize("step", ["da", "de"])
def test_backends_receive_numpy_design_columns(step):
    a = _paired_nullable()
    before = a.obs.copy()
    seen = {}

    def backend(target, **_):
        seen.update(target.obs.dtypes)
        raise RuntimeError("stop")

    fake = (SimpleNamespace(fit=backend, de=backend), pb.TOOLS_BY_KEY[step], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake), pytest.raises(RuntimeError, match="stop"):
        getattr(pb, step)(a, condition="condition", donor="donor")
    assert [seen[c] for c in ("donor", "condition", "age", "smoker")] == [np.int64, bool, np.float64, object]
    pd.testing.assert_frame_equal(a.obs[before.columns], before)


@pytest.mark.skipif(not _has("fulcrum", "isocline"), reason="DA/DE backends not installed")
@pytest.mark.parametrize("drift", ["nullable", "duplicate_names"])
def test_live_da_de_unchanged_by_schema_drift(drift):
    """Nullable columns or duplicate cell/gene names give exactly the NumPy, unique-name statistics."""
    drifted = _paired_nullable()
    plain = drifted.copy()
    plain.obs = plain.obs[["donor", "condition"]].astype({"donor": np.int64, "condition": bool})
    if drift == "duplicate_names":
        drifted = plain.copy()
        drifted.obs_names = ["c0", "c0", *plain.obs_names[2:]]
        drifted.var_names = ["G0", "G0", *plain.var_names[2:]]
    lfc, tables = [], []
    for a in (plain, drifted):
        pb.da(a, condition="condition", donor="donor", device="cpu")
        pb.de(a, condition="condition", donor="donor", backend="cpu")
        lfc.append(a.obs[schema.DA_LFC_KEY].to_numpy())
        tables.append(a.uns[schema.DE_UNS_KEY].select_dtypes("number").to_numpy())
    assert np.ptp(lfc[0]) > 0
    np.testing.assert_array_equal(lfc[0], lfc[1])
    np.testing.assert_array_equal(tables[0], tables[1])


def test_grn_rejects_ambiguous_tf_name():
    a = _make_homogeneous_scrna_null(12, n_genes=3)
    a.var_names = ["G0", "G1", "G1"]
    fit = mock.Mock(side_effect=RuntimeError("fitted"))
    fake = (SimpleNamespace(fit=fit), pb.TOOLS_BY_KEY["grn"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        with pytest.raises(ValueError, match="'G1' matches several columns"):
            pb.grn(a, tf_names=["G0", "G1"])
        with pytest.raises(RuntimeError, match="fitted"):
            pb.grn(a, tf_names=["G0", 2])


def test_live_grn_repeated_tf_with_dataframe_prior():
    pytest.importorskip("nomos")
    a = _make_homogeneous_scrna_null(120, n_genes=12)
    prior = pd.DataFrame(np.random.default_rng(0).random((2, 12)), index=["G3", "G7"], columns=a.var_names)
    weights = []
    for tfs in (["G3", "G7"], ["G3", "G7", "G3", 7]):
        _, res = pb.grn(a, tf_names=tfs, prior=prior, device="cpu", return_result=True)
        assert list(res.tf_names) == ["G3", "G7"]
        weights.append(np.asarray(res.weights))
    np.testing.assert_array_equal(weights[0], weights[1])


def test_live_denovo_assembly_strand_and_mate_swap(tmp_path):
    pytest.importorskip("weft")
    rng = np.random.default_rng(3)

    def rc(seq):
        return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    transcripts = ["".join(rng.choice(list("ACGT"), 900)) for _ in range(2)]
    fragments = [t[s : s + 250] for t in transcripts for s in rng.integers(0, 651, size=600)]
    mates = {"sense": [f[:100] for f in fragments], "antisense": [rc(f[-100:]) for f in fragments]}
    for name, reads in mates.items():
        (tmp_path / f"{name}.fq").write_text("".join(f"@r{i}\n{r}\n+\n{'I' * 100}\n" for i, r in enumerate(reads)))

    def assemble(r1, r2, stranded):
        out = tmp_path / "out.fa"
        pb.assemble_transcriptome(
            tmp_path / f"{r1}.fq", out, r2_paths=tmp_path / f"{r2}.fq", stranded=stranded, threads=1
        )
        return sorted("".join(rec.split("\n")[1:]) for rec in out.read_text().split(">")[1:])

    forward = assemble("sense", "antisense", "forward")
    assert len(forward) == 2 and all(any(c in t for t in transcripts) for c in forward)
    assert assemble("antisense", "sense", "reverse") == forward
    assert assemble("antisense", "sense", "forward") == sorted(map(rc, forward))
    unstranded = [
        sorted(min(c, rc(c)) for c in assemble(*pair, "auto"))
        for pair in (("sense", "antisense"), ("antisense", "sense"))
    ]
    assert unstranded[0] == unstranded[1] == sorted(min(c, rc(c)) for c in forward)
