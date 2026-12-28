"""Case-insensitive search that does not depend on the locale of the database.

``lower()`` follows the default collation, and under libc ``C`` it leaves every
letter outside ASCII alone. Naming a Unicode collation gives the same answer on
every server. Text and term are folded by the same expression: Python and
PostgreSQL disagree about letters such as "İ", so Python folds neither.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from sqlalchemy import Engine, Integer, case, cast, collate, func, literal, select, text
from sqlalchemy.orm import Session

from app.core.exceptions import SearchConfigurationError

# In order of preference: built in since PostgreSQL 17, then ICU's root locale.
_COLLATIONS = ("pg_c_utf8", "und-x-icu")
_MIXED_CASE, _LOWER_CASE = "ÉTÉ ПОГОДА", "été погода"
_INSTALLED = text(
    "SELECT collname FROM pg_catalog.pg_collation"
    " WHERE collnamespace = 'pg_catalog'::regnamespace AND collisdeterministic"
    " AND collencoding IN (-1, pg_char_to_encoding(getdatabaseencoding()))"
)
_chosen: WeakKeyDictionary[Engine, str | None] = WeakKeyDictionary()


def _fold(value: Any, collation: str | None) -> Any:
    return func.lower(value if collation is None else collate(value, collation))


def search_collation(db: Session) -> str | None:
    """The collation to fold with; ``None`` is the default one of the database.

    Raises ``SearchConfigurationError`` when nothing on the server folds letters
    outside ASCII. That is asked again next time, so a repair needs no restart.
    """
    engine = db.get_bind().engine
    if engine not in _chosen:
        _chosen[engine] = _choose_collation(db)
    return _chosen[engine]


def _choose_collation(db: Session) -> str | None:
    # Another encoding could not even represent the letters to try.
    if db.scalar(text("SELECT getdatabaseencoding()")) == "UTF8":
        installed = set(db.scalars(_INSTALLED))
        for name in (*(name for name in _COLLATIONS if name in installed), None):
            if db.scalar(select(_fold(literal(_MIXED_CASE), name))) == _LOWER_CASE:
                return name
    raise SearchConfigurationError


@dataclass(frozen=True)
class FoldedSearch:
    """What the user typed, with the collation that compares it."""

    typed: str
    collation: str | None

    @classmethod
    def of(cls, db: Session, search: str | None) -> FoldedSearch | None:
        """``None`` for a blank search, which must work on any database."""
        typed = search.strip() if isinstance(search, str) else ""
        return cls(typed, search_collation(db)) if typed else None

    @property
    def term(self) -> Any:
        return self.fold(literal(self.typed))

    def fold(self, value: Any) -> Any:
        return _fold(value, self.collation)

    def position(self, column: Any) -> Any:
        """Where the term starts in the folded text, from 1; 0 if it is absent."""
        return func.strpos(self.fold(column), self.term)

    def excerpt(self, column: Any, length: int) -> Any:
        """``length`` characters of the original text with the term in the middle."""
        spare = length - func.char_length(self.term, type_=Integer)
        lead = func.greatest(spare, 0, type_=Integer) // 2
        return func.substr(column, func.greatest(self._start(column) - lead, 1), length)

    def _start(self, column: Any) -> Any:
        """``position`` counted in the original text.

        Folding can lengthen a text (ICU turns "İ" into two characters). Only then
        is it worth adding up what each character became.
        """
        position = self.position(column)
        characters = func.unnest(func.string_to_array(column, None))
        letters = characters.table_valued(
            "letter", with_ordinality="place", name="letters"
        ).render_derived()
        folded_length = func.char_length(self.fold(letters.c.letter))
        ends = select(
            func.sum(folded_length).over(order_by=letters.c.place).label("folded_end")
        ).subquery("ends")
        whole_letters = select(cast(func.count(), Integer)).where(ends.c.folded_end < position)
        same_length = func.char_length(self.fold(column)) == func.char_length(column)
        return case((same_length, position), else_=whole_letters.scalar_subquery() + 1)
