from helpdesk.preprocessing import TextPreprocessor, build_vocabulary


def test_normalization_lowercase_and_whitespace(preprocessor):
    assert preprocessor.normalize("  B.Tech   ADMISSION!!  ") == "btech admission"
    assert preprocessor.tokens("Fees, Hostel & Library") == ["fee", "hostel", "library"]


def test_stopwords_removed(preprocessor):
    tokens = preprocessor.tokens("What is the hostel fee?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "hostel" in tokens
    assert "fee" in tokens


def test_negation_is_preserved(preprocessor):
    tokens = preprocessor.tokens("Is the hostel not available for first year students?")
    assert "not" in tokens


def test_abbreviation_normalized(preprocessor):
    tokens = preprocessor.tokens("B.Tech CSE eligibility and CGPA")
    assert "btech" in tokens
    assert "cgpa" in tokens


def test_synonyms_canonicalized(preprocessor):
    assert "fee" in preprocessor.tokens("What are the fees?")
    assert "admission" in preprocessor.tokens("How do I get a seat?")


def test_spelling_error_repaired(preprocessor):
    tokens = preprocessor.tokens("What is the admissons process?")
    assert "admission" in tokens


def test_spelling_repair_can_be_disabled(kb):
    vocab = build_vocabulary(kb["question"] + " " + kb["aliases"])
    no_spell = TextPreprocessor(vocab, spell_correct=False)
    assert "admissons" in no_spell.tokens("What is the admissons process?")


def test_empty_and_non_string_input(preprocessor):
    assert preprocessor.preprocess("") == ""
    assert preprocessor.preprocess("   ") == ""
    assert preprocessor.preprocess(None) == ""


def test_important_domain_terms_survive(preprocessor):
    tokens = preprocessor.tokens("When are semester examinations and revaluation?")
    assert "exam" in tokens
    assert "revaluation" in tokens
