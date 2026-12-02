"""
Unit tests for AliasStructure, parse_generator, and confounding analysis.
"""

import pytest

from prompt_prism.design.aliasing import AliasStructure, multiply_words, parse_generator
from prompt_prism.design.generators import parse_generator as generators_parse_generator


def test_multiply_words():
    assert multiply_words("A", "A") == ""
    assert multiply_words("AB", "BC") == "AC"
    assert multiply_words("ABCE", "BCDF") == "ADEF"
    assert multiply_words("ABCD", "ABCD") == ""


def test_multiply_words_signed_and_multichar():
    assert multiply_words("A", "-ABCD") == "-BCD"
    assert multiply_words("-ABCD", "-ABCE") == "DE"
    assert multiply_words("-ABCD", "ABCE") == "-DE"
    assert multiply_words("ABCD", "-ABCD") == "-I"
    assert multiply_words("I", "ABC") == "ABC"
    assert multiply_words("-I", "ABC") == "-ABC"
    assert multiply_words("X1 X2", "X2 X3") == "X1 X3"
    assert multiply_words("X1X2", "X2X3") == "X1 X3"
    assert multiply_words("AA AB", "AB AC") == "AA AC"
    assert multiply_words("AAAB", "ABAC", known_factors=["AA", "AB", "AC"]) == "AA AC"


def test_parse_generator_signed_multichar_and_errors():
    assert parse_generator is generators_parse_generator
    assert parse_generator("E=ABCD") == (1, "E", ["A", "B", "C", "D"])
    assert parse_generator("E = A B C D") == (1, "E", ["A", "B", "C", "D"])
    assert parse_generator("D=-ABC") == (-1, "D", ["A", "B", "C"])
    assert parse_generator("D = - A B C") == (-1, "D", ["A", "B", "C"])
    assert parse_generator("D=+ABC") == (1, "D", ["A", "B", "C"])
    assert parse_generator("X4=-X1X2X3") == (-1, "X4", ["X1", "X2", "X3"])
    assert parse_generator("X4 = -X1 X2 X3") == (-1, "X4", ["X1", "X2", "X3"])
    assert parse_generator("AD=AA AB AC") == (1, "AD", ["AA", "AB", "AC"])
    assert parse_generator("AD=AAABAC", known_factors=["AA", "AB", "AC", "AD"]) == (
        1,
        "AD",
        ["AA", "AB", "AC"],
    )

    for bad in ("DABC", "D=", "D=-", "=ABC", "A=B=C", "A B=CD", "D=--ABC", "", "D=A-B"):
        with pytest.raises(ValueError):
            parse_generator(bad)


def test_alias_structure_res_iv():
    # 2(6-2)IV with generators E=ABC, F=BCD -> I = ABCE = BCDF = ADEF
    alias = AliasStructure(["E=ABC", "F=BCD"])
    assert alias.resolution == 4
    assert set(alias.defining_relation) == {"ABCE", "BCDF", "ADEF"}

    # In Res IV, main effect A is aliased with 3-factor interactions: BCE, DEF
    a_aliases = alias.get_aliases_for_term("A", max_order=3)
    assert "BCE" in a_aliases or "DEF" in a_aliases

    # 2-factor interaction AB is aliased with CE
    ab_aliases = alias.get_aliases_for_term("AB", max_order=2)
    assert "CE" in ab_aliases


def test_alias_structure_res_v():
    # 2(5-1)V with generator E=ABCD -> I = ABCDE
    alias = AliasStructure(["E=ABCD"])
    assert alias.resolution == 5
    assert alias.defining_relation == ["ABCDE"]
    # Main effects aliased with 4-factor interactions only
    a_aliases = alias.get_aliases_for_term("A", max_order=3)
    assert a_aliases == []


def test_alias_structure_signed_fold_over():
    # Fold-over generator D=-ABC must have Resolution 4 (not 5!)
    alias = AliasStructure(["D=-ABC"])
    assert alias.resolution == 4
    assert alias.defining_relation == ["-ABCD"]
    assert alias.get_aliases_for_term("A", max_order=3) == ["-BCD"]
    assert alias.get_aliases_for_term("AB", max_order=2) == ["-CD"]
    assert alias.get_aliases_for_term("ABCD", max_order=4) == ["-I"]
    assert alias.get_aliases_for_term("-ABCD", max_order=4) == ["I"]

    # Two negative generators produce a positive generalized interaction word
    alias2 = AliasStructure(["E=-ABC", "F=-BCD"])
    assert alias2.resolution == 4
    assert set(alias2.defining_relation) == {"-ABCE", "-BCDF", "ADEF"}


def test_alias_structure_multichar_ids():
    alias_x = AliasStructure(["X4=-X1X2X3"])
    assert alias_x.resolution == 4
    assert alias_x.defining_relation == ["-X1 X2 X3 X4"]
    assert alias_x.get_aliases_for_term("X1", max_order=3) == ["-X2 X3 X4"]
    assert alias_x.get_aliases_for_term("X1 X2", max_order=2) == ["-X3 X4"]
    all_x = alias_x.get_all_aliases(["X1", "X2", "X3", "X4"], max_order=2)
    assert all_x["X1 X2"] == ["-X3 X4"]

    alias_aa = AliasStructure(["AD=AA AB AC"])
    assert alias_aa.resolution == 4
    assert alias_aa.defining_relation == ["AA AB AC AD"]
    assert alias_aa.get_aliases_for_term("AA", max_order=3) == ["AB AC AD"]
    assert alias_aa.get_aliases_for_term("AA AB", max_order=2) == ["AC AD"]
    assert alias_aa.get_aliases_for_term("AA AB AC AD", max_order=4) == ["I"]

    alias_vocab = AliasStructure(["AD=AAABAC"], factors=["AA", "AB", "AC", "AD"])
    assert alias_vocab.resolution == 4
    assert alias_vocab.defining_relation == ["AA AB AC AD"]

    alias_lhs = AliasStructure(["AA=BC"])
    assert alias_lhs.resolution == 3
    assert alias_lhs.get_aliases_for_term("AA", max_order=2) == ["BC"]


def test_alias_structure_cancellation_identity_and_low_res_warning():
    # Repeated letters in basic_words cancel mod 2: D=AAB -> I = BD (Resolution 2)
    alias = AliasStructure(["D=AAB"])
    assert alias.basic_words == ["BD"]
    assert alias.defining_relation == ["BD"]
    assert alias.resolution == 2
    assert alias.get_aliases_for_term("B", max_order=2) == ["D"]
    assert alias.get_aliases_for_term("BD", max_order=2) == ["I"]
    summary = alias.summary()
    assert "WARNING" in summary
    assert "Resolution < III" in summary

    # Standard Res III term aliased with intercept
    alias_res3 = AliasStructure(["C=AB"])
    assert alias_res3.get_aliases_for_term("ABC", max_order=3) == ["I"]

    # Resolution I design (D=I) warns in summary and aliases D with I
    alias_res1 = AliasStructure(["D=I"])
    assert alias_res1.resolution == 1
    assert alias_res1.get_aliases_for_term("D", max_order=1) == ["I"]
    assert "WARNING" in alias_res1.summary()

    # Malformed generators must raise ValueError rather than being silently skipped
    with pytest.raises(ValueError):
        AliasStructure(["not_a_generator"])
