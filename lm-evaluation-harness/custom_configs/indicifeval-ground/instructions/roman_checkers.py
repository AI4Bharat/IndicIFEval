"""Checkers for the romanized splits (`<lang>_roman`).

The romanized splits hold the same rows as the native-script splits, with the prompt transliterated into Latin script
(see the dataset card). A `<lang>_roman_instructions.py` module builds its checkers from the native `<lang>_instructions`
module with `build()`; only the parts that depend on the script change:

* Spelling: romanized Indic text has no standard spelling, so wherever a checker matches text from the instruction
  (keywords, keyword frequency, forbidden words, first word of a paragraph, end phrase, postscript marker, section
  marker, constrained-response options), the response and the expected text are compared after `normalize_roman`:
  lowercase, Latin diacritics removed (a with macron -> a), doubled vowels collapsed (aa -> a, ee/ii -> i, oo/uu -> u).
  Native-script text is left as it is (rows whose answer must be in a native script keep native kwargs).
* Words and sentences are counted with the English (Latin-script) rules of this harness; a danda (U+0964 / U+0965)
  in a romanized answer ends a sentence like a full stop.
* Constrained-response options are the canonical romanized options quoted by every `<lang>_roman` prompt, matched
  after `normalize_roman` and without their trailing full stop.

Everything else (formatting checks, letter frequency with an ASCII letter, response language, ...) is the native
checker unchanged.
"""

import importlib
import re
import unicodedata


# --------------------------------------------------------------------------- spelling normalization


def _strip_latin_diacritics(text):
    out = []
    latin_base = False
    for ch in text:
        # A decomposed Latin letter can be followed by several combining accents.
        # Decomposing the entire string would also change native-script characters.
        if latin_base and unicodedata.combining(ch):
            continue
        latin_base = ch.isalpha() if ch.isascii() else unicodedata.name(ch, "").startswith("LATIN")
        if latin_base and not ch.isascii():
            out.extend(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.category(c).startswith("M"))
        else:
            out.append(ch)
    return "".join(out)


def normalize_roman(text):
    """Lowercase, remove Latin diacritics, collapse doubled vowels. Non-Latin characters are kept unchanged."""
    text = _strip_latin_diacritics(text.lower())
    text = re.sub(r"a{2,}", "a", text)
    text = re.sub(r"(?:ee|ii)+", "i", text)
    text = re.sub(r"i{2,}", "i", text)
    text = re.sub(r"(?:oo|uu)+", "u", text)
    text = re.sub(r"u{2,}", "u", text)
    return text


def _normalize_value(value):
    if isinstance(value, str):
        return normalize_roman(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    return value


# --------------------------------------------------------------------------- Latin-script counting


_DANDA = re.compile(r"[।॥]")


def _latin_util():
    return importlib.import_module(f"{__package__}.en_instructions_util")


def count_words(text):
    return _latin_util().count_words(text)


def count_sentences(text):
    return _latin_util().count_sentences(_DANDA.sub(".", text))


def split_into_sentences(text):
    return _latin_util().split_into_sentences(_DANDA.sub(".", text))


def _compare(count, threshold, relation):
    if relation == "less than":
        return count < threshold
    if relation == "at least":
        return count >= threshold
    if relation == "exactly":
        return count == threshold
    raise ValueError(f"Unsupported comparison relation {relation!r}")


# --------------------------------------------------------------------------- checker classes


def build(native, constrained_options):
    """The checker classes of a `<lang>_roman` module: the native module's classes, with the script-dependent ones
    replaced. `constrained_options` are the canonical romanized constrained-response options of the language."""

    class NormalizedMatch:
        """Mixin: compare the response and the listed string kwargs after normalize_roman."""

        NORMALIZED_KWARGS = ()

        def build_description(self, *args, **kwargs):
            for key in self.NORMALIZED_KWARGS:
                if kwargs.get(key) is not None:
                    kwargs[key] = _normalize_value(kwargs[key])
            return super().build_description(*args, **kwargs)

        def check_following(self, value):
            return super().check_following(normalize_roman(value))

    class KeywordChecker(NormalizedMatch, native.KeywordChecker):
        NORMALIZED_KWARGS = ("keywords",)

    class KeywordFrequencyChecker(NormalizedMatch, native.KeywordFrequencyChecker):
        NORMALIZED_KWARGS = ("keyword",)

    class ForbiddenWords(NormalizedMatch, native.ForbiddenWords):
        NORMALIZED_KWARGS = ("forbidden_words",)

    class ParagraphFirstWordCheck(NormalizedMatch, native.ParagraphFirstWordCheck):
        NORMALIZED_KWARGS = ("first_word",)

    class EndChecker(NormalizedMatch, native.EndChecker):
        NORMALIZED_KWARGS = ("end_phrase",)

    class PostscriptChecker(NormalizedMatch, native.PostscriptChecker):
        NORMALIZED_KWARGS = ("postscript_marker",)

        def build_description(self, *args, **kwargs):
            if kwargs.get("postscript_marker") in ("P.S.", "P.P.S"):  # keep the native English patterns (p. s. ...)
                return native.PostscriptChecker.build_description(self, *args, **kwargs)
            return super().build_description(*args, **kwargs)

    class SectionChecker(NormalizedMatch, native.SectionChecker):
        NORMALIZED_KWARGS = ("section_spliter",)

    class ConstrainedResponseChecker(native.ConstrainedResponseChecker):
        def build_description(self, *args, **kwargs):
            description = super().build_description(*args, **kwargs)
            self._constrained_responses = tuple(constrained_options)
            return description

        def check_following(self, value):
            value = normalize_roman(value.strip())
            return any(normalize_roman(o).rstrip(" .") in value for o in self._constrained_responses)

    class NumberOfSentences(native.NumberOfSentences):
        def check_following(self, value):
            return _compare(count_sentences(value), self._num_sentences_threshold, self._comparison_relation)

    class NumberOfWords(native.NumberOfWords):
        def check_following(self, value):
            return _compare(count_words(value), self._num_words, self._comparison_relation)

    class KeySentenceChecker(native.KeySentenceChecker):
        def check_following(self, value):
            sentences = split_into_sentences(value)
            return sum(sentence in sentences for sentence in self._key_sentences) == self._num_sentences

    namespace = {name: obj for name, obj in vars(native).items() if isinstance(obj, type)}
    namespace.update(
        {
            cls.__name__: cls
            for cls in (
                KeywordChecker,
                KeywordFrequencyChecker,
                ForbiddenWords,
                ParagraphFirstWordCheck,
                EndChecker,
                PostscriptChecker,
                SectionChecker,
                ConstrainedResponseChecker,
                NumberOfSentences,
                NumberOfWords,
                KeySentenceChecker,
            )
        }
    )
    for cls in namespace.values():
        if cls.__module__ == __name__:
            cls.__qualname__ = cls.__name__
    return namespace
