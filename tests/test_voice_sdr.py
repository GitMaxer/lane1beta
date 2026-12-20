"""Small contracts for stable word-level voice SDR addresses."""

import unicodedata

from ziwago.cognition.language.word_address import word_addresses


def test_punctuation_is_removed_and_word_order_is_preserved():
    words = word_addresses("Hello, brave—world!")
    reordered = word_addresses("world; Hello brave.")

    assert len(words) == 3
    assert reordered == [words[2], words[0], words[1]]


def test_word_address_is_position_independent_and_repeatable():
    word = word_addresses("Кот")[0]

    assert word_addresses("дом Кот у окна")[1] == word
    assert word_addresses("Кот")[0] == word


def test_nfc_normalization_gives_same_address():
    composed = "ёж"
    decomposed = unicodedata.normalize("NFD", composed)

    assert word_addresses(composed) == word_addresses(decomposed)


def test_cyrillic_words_and_case_are_kept_distinct():
    addresses = word_addresses("Кот кот пёс пес")

    assert len(addresses) == 4
    assert len(set(addresses)) == 4


def test_short_words_and_pronouns_receive_sdr_addresses_not_token_ids():
    addresses = word_addresses("I We я мы")

    assert len(addresses) == 4
    assert all(isinstance(address, int) and address >= 65536 for address in addresses)
    assert len(set(addresses)) == 4
