"""
Unit tests for Factor, Level, FactorType, and FactorSet.
"""

from prompt_prism.core.factors import Factor, FactorSet, Level


def test_level_creation():
    lvl0 = Level(code=0, name="Off", content="")
    lvl1 = Level(code=1, name="On", content="You are an expert.")
    assert lvl0.code == 0
    assert lvl0.name == "Off"
    assert lvl1.content == "You are an expert."


def test_factor_binary_creation():
    factor = Factor.binary(
        name="persona",
        level_0_content="",
        level_1_content="You are a data scientist.",
        id="A",
        description="Persona factor",
    )
    assert factor.id == "A"
    assert factor.name == "persona"
    assert len(factor.levels) == 2
    assert factor.get_level(0).content == ""
    assert factor.get_level(1).content == "You are a data scientist."
    assert factor.get_level("On").content == "You are a data scientist."


def test_factor_set_management():
    f_set = FactorSet()
    f1 = Factor.binary(name="persona", level_1_content="Expert persona")
    f2 = Factor.binary(name="few_shot", level_1_content="3 examples")
    f3 = Factor.binary(name="cot", level_1_content="Step by step")

    f_set.add(f1)
    f_set.add(f2)
    f_set.add(f3)

    assert len(f_set) == 3
    assert f1.id == "A"
    assert f2.id == "B"
    assert f3.id == "C"

    assert f_set.ids == ["A", "B", "C"]
    assert f_set.names == ["persona", "few_shot", "cot"]
    assert f_set["A"].name == "persona"
    assert f_set["few_shot"].id == "B"
    assert f_set[2].name == "cot"


def test_factor_set_serialization():
    factors = [
        Factor.binary(name="persona", level_1_content="p1"),
        Factor.binary(name="cot", level_1_content="c1"),
    ]
    f_set = FactorSet(factors)
    dict_data = f_set.to_dict()
    reconstructed = FactorSet.from_dict(dict_data)

    assert len(reconstructed) == 2
    assert reconstructed["persona"].get_level(1).content == "p1"


def test_core_subpackage_exports():
    import prompt_prism.core as core_pkg
    from prompt_prism.core import (
        CallableLLM,
        CoverageSpec,
        EnvelopeValidationResult,
        LLMClient,
        LLMResponse,
        OperatingEnvelopeSpec,
        PromptEvidenceState,
        PromptSelectionReport,
        PromptStabilityCertificate,
        canonical_json_sha256,
        validate_schema_version,
    )

    for sym_name in (
        "PromptEvidenceState",
        "OperatingEnvelopeSpec",
        "EnvelopeValidationResult",
        "PromptStabilityCertificate",
        "PromptSelectionReport",
        "CoverageSpec",
        "canonical_json_sha256",
        "validate_schema_version",
        "LLMClient",
        "LLMResponse",
        "CallableLLM",
    ):
        assert sym_name in core_pkg.__all__
    assert PromptEvidenceState.PREDICTED == "predicted"
    assert OperatingEnvelopeSpec is not None
    assert EnvelopeValidationResult is not None
    assert PromptStabilityCertificate is not None
    assert PromptSelectionReport is not None
    assert CoverageSpec is not None
    assert callable(canonical_json_sha256)
    assert callable(validate_schema_version)
    assert LLMClient is not None and LLMResponse is not None and CallableLLM is not None


def test_factor_default_levels_tuple_levels_and_level_empty_name():
    # validate_default=True populates default binary levels when levels omitted
    f_default = Factor(name="x")
    assert len(f_default.levels) == 2
    assert f_default.get_level(0).name == "Disabled"
    assert f_default.get_level(1).name == "Enabled"

    # Tuple levels (plain values and (name, content) pairs)
    f_tuple = Factor(name="y", levels=("off_txt", "on_txt"))
    assert [lvl.content for lvl in f_tuple.levels] == ["off_txt", "on_txt"]

    f_pairs = Factor(name="z", levels=(("Off", ""), ("On", "Expert")))
    assert f_pairs.get_level("On").content == "Expert"

    # Level(code=0, content="") defaults name to "Level 0" (never "")
    assert Level(code=0, content="").name == "Level 0"
    assert Level(code=3, content="   ").name == "Level 3"
    assert Level(code=1, content="Short").name == "Short"


def test_factor_get_level_numpy_int_and_keyerror():
    import numpy as np
    import pytest

    factor = Factor.binary(
        name="rule", level_0_content="off", level_1_content="on", id="A"
    )
    assert factor.get_level(np.int64(0)).content == "off"
    assert factor.get_level(np.int64(1)).content == "on"
    assert factor.get_level(np.int32(1)).content == "on"
    assert factor.get_level("1").content == "on"

    with pytest.raises(KeyError):
        factor.get_level(99)
    with pytest.raises(KeyError):
        factor.get_level("does_not_exist")
    with pytest.raises(KeyError):
        factor.get_level(True)


def test_factorset_canonical_ids_aliases_and_duplicate_guards():
    import numpy as np
    import pytest

    # Bijective base-25 skipping 'I', safe past 650
    assert FactorSet.generate_doe_id(0) == "A"
    assert FactorSet.generate_doe_id(7) == "H"
    assert FactorSet.generate_doe_id(8) == "J"
    assert FactorSet.generate_doe_id(24) == "Z"
    assert FactorSet.generate_doe_id(25) == "AA"
    assert FactorSet.generate_doe_id(649) == "ZZ"
    assert FactorSet.generate_doe_id(650) == "AAA"
    assert FactorSet.generate_doe_id(651) == "AAB"

    generated = [FactorSet.generate_doe_id(i) for i in range(700)]
    assert len(set(generated)) == 700
    assert all("I" not in fid for fid in generated)

    with pytest.raises(ValueError):
        FactorSet.generate_doe_id(-1)
    with pytest.raises(TypeError):
        FactorSet.generate_doe_id(True)  # type: ignore[arg-type]

    # Auto-assignment skips already-used explicit IDs
    fset = FactorSet()
    fset.add(Factor.binary("second_slot", id="B"))
    fset.add(Factor.binary("first_auto"))
    fset.add(Factor.binary("third_auto"))
    assert fset.ids == ["B", "A", "C"]
    assert fset.resolve_factor_id("B") == "B"
    assert fset.resolve_factor_id("first_auto") == "A"
    assert fset.get(np.int64(1)) is fset["A"]

    with pytest.raises(KeyError):
        fset.resolve_factor_id("missing")

    # Duplicate ID and duplicate name raise ValueError without mutating rejected Factor
    dup_id_factor = Factor.binary("brand_new_name", id="B")
    with pytest.raises(ValueError, match="Factor ID collision"):
        fset.add(dup_id_factor)
    assert dup_id_factor.id == "B"

    dup_name_factor = Factor.binary("first_auto")
    with pytest.raises(ValueError, match="Duplicate factor name"):
        fset.add(dup_name_factor)
    assert dup_name_factor.id == ""


def test_from_candidate_demos_excludes_id_metadata():
    fset = FactorSet.from_candidate_demos(
        [{"id": "row_99", "question": "2+2?", "target": "4"}],
        field_style="xml",
        multi_turn=False,
    )
    lvl1_text = str(fset[0].get_level(1).content)
    assert "<question>2+2?</question>" in lvl1_text
    assert "<id>" not in lvl1_text
    assert "row_99" not in lvl1_text


def test_design_matrix_coded_from_dataframe_and_experiment_results_guards(tmp_path):
    import pandas as pd
    import pytest

    from prompt_prism.core.models import (
        DesignMatrix,
        ExperimentResults,
        RunConfig,
        Trial,
    )

    dm = DesignMatrix(
        plan_id="2x2",
        factor_ids=["A", "B"],
        runs=[
            RunConfig(run_id=1, factor_levels={"A": 0, "B": 0}),
            RunConfig(run_id=2, factor_levels={"A": 1, "B": 0}),
            RunConfig(run_id=3, factor_levels={"A": 0, "B": 1}),
            RunConfig(run_id=4, factor_levels={"A": 1, "B": 1}),
        ],
    )

    df_01 = dm.to_dataframe(coded=False)
    assert set(df_01["A"]) == {0, 1}
    assert dm.to_dataframe().equals(df_01)

    df_pm1 = dm.to_dataframe(coded=True)
    assert list(df_pm1["A"]) == [-1, 1, -1, 1]
    assert list(df_pm1["B"]) == [-1, -1, 1, 1]

    dm_3lvl = DesignMatrix(
        plan_id="3lvl",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 2})],
    )
    with pytest.raises(ValueError, match="non-binary"):
        dm_3lvl.to_dataframe(coded=True)

    # Non-integer DataFrame index without run_id column
    str_df = pd.DataFrame({"A": [0, 1], "B": [1, 0]}, index=["row_a", "row_b"])
    rebuilt = DesignMatrix.from_dataframe(str_df)
    assert [r.run_id for r in rebuilt.runs] == [1, 2]
    assert rebuilt.runs[0].factor_levels == {"A": 0, "B": 1}

    # Empty ExperimentResults summary_by_run guard
    empty_res = ExperimentResults(experiment_id="empty", design=dm, trials=[])
    summary_empty = empty_res.summary_by_run()
    assert summary_empty.empty
    assert summary_empty.index.name == "run_id"
    assert empty_res.summary_by_run(metric_name="accuracy").empty

    # Collision protection in ExperimentResults.to_dataframe()
    trial = Trial(
        trial_id="t1",
        run_id=2,
        sample_id="s_unicode_é",
        factor_levels={"A": 1, "B": 0},
        metrics={"A": 0.99, "run_id": 0.5, "exact_match": 1.0},
        metadata={"run_id": "corrupt", "A": "corrupt", "env_id": "prod"},
    )
    res = ExperimentResults(experiment_id="exp1", design=dm, trials=[trial])
    df_res = res.to_dataframe()
    assert int(df_res["run_id"].iloc[0]) == 2
    assert int(df_res["A"].iloc[0]) == 1
    assert df_res["sample_id"].iloc[0] == "s_unicode_é"
    assert df_res["env_id"].iloc[0] == "prod"
    assert df_res["exact_match"].iloc[0] == 1.0
    assert df_res["metric.A"].iloc[0] == 0.99
    assert df_res["metadata.run_id"].iloc[0] == "corrupt"

    # ExperimentResults.to_csv creates parent directories and writes UTF-8
    csv_path = res.to_csv(tmp_path / "nested" / "sub" / "results.csv")
    assert csv_path.exists()
    text = csv_path.read_text(encoding="utf-8")
    assert "s_unicode_é" in text
    loaded_csv = pd.read_csv(csv_path)
    assert int(loaded_csv["run_id"].iloc[0]) == 2
    assert int(loaded_csv["A"].iloc[0]) == 1
