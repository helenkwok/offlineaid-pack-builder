from normalise import (
    has_verbatim_ngram,
    normalise_and_stem_arabic,
    normalise_arabic,
    stem_arabic,
)


def test_normalise_arabic_strips_diacritics_and_dagger_alef():
    normalised = normalise_arabic("الرَّحْمٰنِ")

    assert "ّ" not in normalised
    assert "ٰ" not in normalised
    assert "ِ" not in normalised


def test_normalise_arabic_rewrites_alef_variants():
    assert normalise_arabic("آمنة").startswith("ا")
    assert "آ" not in normalise_arabic("آمنة")


def test_stem_arabic_strips_common_suffixes():
    assert stem_arabic("بيتها") == "بيت"


def test_stem_arabic_strips_definite_article():
    assert stem_arabic("الكتاب").startswith("ك")


def test_normalise_and_stem_arabic_collapses_orthographic_forms():
    assert normalise_and_stem_arabic("آمنة وبيتها") == "امن وبيت"


def test_arabic_groundedness_accepts_stemmed_three_gram_overlap():
    response = "علامات الاحتيال تشمل الضغط العاطفي والوعود غير الواقعية."
    chunk = "قد يستخدم المحتالون الضغوط العاطفية والوعود غير الواقعية لاقناعك."

    assert has_verbatim_ngram(
        normalise_and_stem_arabic(response),
        normalise_and_stem_arabic(chunk),
        n=3,
    )
