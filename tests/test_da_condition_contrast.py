"""`pb.da` and `pb.run_scrna` must test the condition or contrast the caller asked for."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import panbiota as pb


def _cohort(levels=("ctrl", "stim"), donors=16, cells=100):
    """Balanced batch x condition cohort where only `batch` changes cell-state abundance."""
    rng = np.random.default_rng(0)
    rows, latent = [], []
    for d in range(donors):
        batch, level = d % 2, (d // 2) % len(levels)
        z = rng.normal(size=(cells, 6))
        z[rng.random(cells) < 0.2 + 0.5 * batch, 0] += 6
        latent.append(z)
        rows += [(f"d{d:02d}", f"b{batch}", levels[level], level + 1.0)] * cells
    obs = pd.DataFrame(rows, columns=["donor", "batch", "condition", "dose"]).rename(index=str)
    adata = ad.AnnData(np.ones((len(obs), 3), dtype=np.float32), obs=obs)
    adata.obsm["X_panbiota"] = np.vstack(latent).astype(np.float32)
    return adata


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"condition": "condition"}, "condition"),
        ({"condition": "condition", "design": "~ batch + condition"}, "condition"),
        ({"condition": "condition", "design": "~ batch + condition", "contrast": "batch"}, "batch"),
        ({"design": "~ batch + condition"}, None),
    ],
)
def test_da_forwards_condition_contrast(kwargs, expected):
    def fit(target, contrast=None, **_):
        for key in ("lfc", "fdr", "sig"):
            target.obs[f"fulcrum_da_{key}"] = 0
        fit.contrast = contrast
        return SimpleNamespace(contrast_name="x", da_sig=np.zeros(1), n_leaves=1, calibration_regime="x")

    backend = (SimpleNamespace(fit=fit), pb.TOOLS_BY_KEY["da"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=backend):
        pb.da(_cohort(cells=2), donor="donor", **kwargs)
    assert fit.contrast == expected


def _run_scrna_contrasts(contrast):
    with mock.patch.multiple(
        "panbiota.pipelines._sc",
        pp=mock.DEFAULT,
        embed=mock.DEFAULT,
        cluster=mock.DEFAULT,
        da=mock.DEFAULT,
        de=mock.DEFAULT,
    ) as steps:
        pb.run_scrna(
            _cohort(cells=2),
            condition="condition",
            donor="donor",
            run_traj=False,
            formula="~ batch + condition",
            contrast=contrast,
        )
    return steps["da"].call_args.kwargs["contrast"], steps["de"].call_args.kwargs["contrast"]


@pytest.mark.parametrize("contrast", [np.array([0.0, 1.0, 0.0]), [0, 1, 0], (0, 1, 0)])
def test_run_scrna_forwards_numeric_contrast_to_da(contrast):
    da_contrast, de_contrast = _run_scrna_contrasts(contrast)
    assert da_contrast is contrast and de_contrast is contrast


@pytest.mark.parametrize(
    "contrast",
    [
        ("condition", "stim", "ctrl"),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array(1.0),
    ],
)
def test_run_scrna_warns_when_da_cannot_use_contrast(contrast):
    with pytest.warns(UserWarning, match="only supported by DE"):
        da_contrast, de_contrast = _run_scrna_contrasts(contrast)
    assert da_contrast is None and de_contrast is contrast


def test_live_da_tests_condition_not_first_design_term():
    pytest.importorskip("fulcrum")

    def run(adata, condition="condition", **kwargs):
        return pb.da(adata, condition=condition, donor="donor", return_result=True, **kwargs)[1]

    res = run(_cohort(), design="~ batch + condition")
    assert res.contrast_name == "condition[T.stim]"
    assert not res.da_sig.any()  # The batch shift is not a condition effect.

    three = _cohort(levels=("a", "b", "c"), donors=18)
    assert run(three).contrast_name == "condition"
    assert run(three, "dose", design="~ batch + np.log(dose)").contrast_name == "np.log(dose)"
    assert run(three, "dose", design="~ batch + Q('dose')").contrast_name == "Q('dose')"
    with pytest.raises(ValueError, match="'condition' not found in design"):
        run(three, design="~ batch")
