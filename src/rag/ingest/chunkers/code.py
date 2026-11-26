"""Code chunking (TS§5.3): tree-sitter units for the grammars we have, a line window otherwise.

Tree-sitter path:
1. The top level of the tree is cut into units at the rows where its nodes start (a comment
   right above a node belongs to it). Namespaces, `mod` and `#ifdef` blocks are looked through.
2. A unit over `code_max_tokens` is cut the same way at its children (class → methods). A unit
   without children is cut by rows; a single row over the limit is cut into parts.
3. Neighbouring units are merged while their sum stays within `code_target_tokens`.
4. `symbol` is the full name of the first definition in the chunk (`Greeter.greet`), with
   " (+N)" when the chunk has N more; a chunk inside a definition gets that definition's name.

Units are row ranges that never overlap, so each row is in exactly one chunk.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag.core.config import ChunkingConfig
from rag.ingest.chunkers.base import ChunkBuilder, Lines, Piece, split_rows

if TYPE_CHECKING:
    from tree_sitter import Node, Parser

# Nodes that define a name (functions, classes, methods, types). Wrappers carry one inside.
_DEFINITIONS = frozenset({
    # python
    "function_definition", "class_definition",
    # javascript, typescript, tsx
    "function_declaration", "generator_function_declaration", "class_declaration",
    "abstract_class_declaration", "interface_declaration", "type_alias_declaration",
    "enum_declaration", "method_definition", "lexical_declaration", "variable_declaration",
    # go (function_declaration as above)
    "method_declaration", "type_declaration",
    # rust
    "function_item", "struct_item", "enum_item", "union_item", "trait_item", "impl_item",
    "macro_definition", "type_item",
    # java (class/interface/enum/method declarations as above)
    "record_declaration", "annotation_type_declaration", "constructor_declaration",
    # c, cpp (function_definition as above)
    "struct_specifier", "union_specifier", "enum_specifier", "class_specifier",
    "type_definition",
})  # fmt: skip
_WRAPPERS = frozenset({"decorated_definition", "export_statement", "template_declaration"})
# Containers that are not definitions: their members are units of the enclosing level.
_TRANSPARENT = frozenset({
    "namespace_definition", "linkage_specification", "mod_item", "internal_module", "module",
    "preproc_ifdef", "preproc_if", "preproc_else", "preproc_elif",
})  # fmt: skip
_FUNCTION_VALUES = frozenset({
    "arrow_function", "function_expression", "function", "generator_function", "class",
})  # fmt: skip


@dataclass(frozen=True, slots=True)
class _Leaf:
    start: int
    end: int
    symbol: str | None  # the definition that starts here
    context: str | None  # the definition this leaf is inside


@dataclass(slots=True)
class _Unit:
    start: int
    last: int
    node: "Node"
    comment: bool


class CodeChunker:
    """Plans the pieces of one code document (see the module docstring)."""

    def __init__(self, config: ChunkingConfig, lines: Lines, builder: ChunkBuilder) -> None:
        self._config = config
        self._lines = lines
        self._builder = builder

    def pieces(self, parser: "Parser | None", text: str) -> list[Piece]:
        if self._lines.trim(0, len(self._lines) - 1) is None:
            return []
        if parser is None:
            return self.window()
        root = parser.parse(text.encode("utf-8")).root_node
        last = len(self._lines) - 1
        parts = _partition(_flatten(root.children), 0, last)
        if not parts:
            return self._merge(self._row_leaves(0, last, None, None))
        leaves: list[_Leaf] = []
        for start, end, node in parts:
            leaves.extend(self._plan(node, start, end, (), _qualified((), node)))
        return self._merge(leaves)

    def window(self) -> list[Piece]:
        """`code_window_lines` rows with `code_window_overlap` shared; shrunk to fit the limit."""
        lines = self._lines
        size, overlap = self._config.code_window_lines, self._config.code_window_overlap
        span = lines.trim(0, len(lines) - 1)
        if span is None:
            return []
        row, last = span
        pieces: list[Piece] = []
        while True:
            rows = size
            while True:
                stop = min(row + rows - 1, last)
                window = lines.trim(row, stop)
                assert window is not None  # `row` is never blank
                piece = Piece(*window)
                if rows == 1 or self._builder.fits(piece):
                    break
                rows = max(1, rows * 3 // 4)
            pieces.append(piece)
            if stop >= last:
                return pieces
            step = max(1, rows - overlap * rows // size)
            row += step
            while lines.blank(row):
                row += 1

    def _plan(
        self, node: "Node", first: int, last: int, scope: tuple[str, ...], symbol: str | None
    ) -> list[_Leaf]:
        node = _core(node)
        context = symbol or ".".join(scope) or None
        if self._lines.cost(first, last) + self._builder.header_cost(context) <= self._limit():
            return [_Leaf(first, last, symbol, ".".join(scope) or None)]
        name = _name(node)
        inner = (*scope, name) if name else scope
        parts = _partition(_members(node), first, last)
        if len(parts) < 2:
            return self._row_leaves(first, last, symbol, ".".join(scope) or None)
        leaves: list[_Leaf] = []
        for i, (start, end, child) in enumerate(parts):
            child_symbol = symbol if i == 0 and symbol else _qualified(inner, child)
            leaves.extend(self._plan(child, start, end, inner, child_symbol))
        return leaves

    def _row_leaves(
        self, first: int, last: int, symbol: str | None, context: str | None
    ) -> list[_Leaf]:
        budget = max(1, self._limit() - self._builder.header_cost(symbol or context))
        ranges = split_rows(self._lines, first, last, budget)
        inside = symbol or context
        return [
            _Leaf(start, end, symbol if i == 0 else None, context if i == 0 else inside)
            for i, (start, end) in enumerate(ranges)
        ]

    def _merge(self, leaves: Sequence[_Leaf]) -> list[Piece]:
        groups: list[list[_Leaf]] = []
        total = 0
        for leaf in leaves:
            cost = self._lines.cost(leaf.start, leaf.end)
            if groups and total + cost <= self._config.code_target_tokens:
                groups[-1].append(leaf)
                total += cost
            else:
                groups.append([leaf])
                total = cost
        pieces: list[Piece] = []
        for group in groups:
            piece = self._piece(group)
            if piece is not None and len(group) > 1 and not self._builder.fits(piece):
                # The planning cost fitted, the exact count does not: keep the units apart.
                pieces.extend(p for leaf in group if (p := self._piece([leaf])) is not None)
            elif piece is not None:
                pieces.append(piece)
        return pieces

    def _piece(self, group: Sequence[_Leaf]) -> Piece | None:
        span = self._lines.trim(group[0].start, group[-1].end)
        if span is None:
            return None
        own = [leaf.symbol for leaf in group if leaf.symbol]
        if own:
            symbol = own[0] + (f" (+{len(own) - 1})" if len(own) > 1 else "")
        else:
            symbol = group[0].context
        return Piece(*span, symbol=symbol)

    def _limit(self) -> int:
        return self._builder.max_tokens


def _last_row(node: "Node") -> int:
    """The last row with text of `node` (a node may end at column 0 after its newline)."""
    end = node.end_point
    if end.column == 0 and end.row > node.start_point.row:
        return end.row - 1
    return end.row


def _is_comment(node: "Node") -> bool:
    return "comment" in node.type


def _text(node: "Node") -> str:
    return node.text.decode("utf-8", errors="replace") if node.text else ""


def _core(node: "Node") -> "Node":
    """The definition inside a wrapper (`export`, decorators, `template<…>`), or the node."""
    while node.type in _WRAPPERS:
        inner = (
            node.child_by_field_name("declaration")
            or node.child_by_field_name("definition")
            or next((c for c in reversed(node.named_children) if c.type in _DEFINITIONS), None)
        )
        if inner is None:
            return node
        node = inner
    return node


def _first_of(node: "Node", kind: str) -> "Node | None":
    if node.type == kind:
        return node
    for child in node.children:
        found = _first_of(child, kind)
        if found is not None:
            return found
    return None


def _name(node: "Node") -> str | None:
    """The name a definition node defines, or None (not a definition, or anonymous)."""
    kind = node.type
    if kind not in _DEFINITIONS:
        return None
    if kind in ("lexical_declaration", "variable_declaration"):  # const f = () => …
        for declarator in node.named_children:
            if declarator.type != "variable_declarator":
                continue
            name = declarator.child_by_field_name("name")
            value = declarator.child_by_field_name("value")
            if name is not None and value is not None and value.type in _FUNCTION_VALUES:
                return _text(name)
        return None
    if kind == "impl_item":  # impl Display for Greeter → Greeter
        target = node.child_by_field_name("type")
        if target is not None and target.type == "generic_type":
            target = target.child_by_field_name("type") or target
        return _text(target) if target is not None else None
    if kind == "type_declaration":  # go: type Greeter struct {…}
        spec = next((c for c in node.named_children if c.type in ("type_spec", "type_alias")), None)
        name = spec.child_by_field_name("name") if spec is not None else None
        return _text(name) if name is not None else None
    declarator = node.child_by_field_name("declarator")
    if declarator is not None:  # c/cpp: the name sits at the end of the declarator chain
        while (inner := declarator.child_by_field_name("declarator")) is not None:
            declarator = inner
        return _text(declarator).replace("::", ".")
    name = node.child_by_field_name("name")
    if name is None:
        return None
    receiver = node.child_by_field_name("receiver")  # go: func (g *Greeter) Greet()
    if receiver is not None and (owner := _first_of(receiver, "type_identifier")) is not None:
        return f"{_text(owner)}.{_text(name)}"
    return _text(name).replace("::", ".")


def _qualified(scope: tuple[str, ...], node: "Node") -> str | None:
    name = _name(_core(node))
    return ".".join((*scope, name)) if name else None


def _members(node: "Node") -> list["Node"]:
    """Children of `node` that start on different rows.

    One-row wrappers are looked through: in `class A {` the body starts on the header row,
    so the members are the body's children.
    """
    current = node
    while True:
        children = current.children
        if len({child.start_point.row for child in children}) > 1:
            return children
        multi = [c for c in children if _last_row(c) > c.start_point.row]
        if not multi:
            return []
        current = max(multi, key=lambda c: _last_row(c) - c.start_point.row)


def _flatten(nodes: Sequence["Node"]) -> list["Node"]:
    """Top-level nodes with transparent containers replaced by their header and members."""
    flat: list[Node] = []
    for node in nodes:
        if node.type in _TRANSPARENT and _last_row(node) > node.start_point.row:
            flat.append(node.children[0] if node.children else node)
            flat.extend(_flatten(_members(node)))
        else:
            flat.append(node)
    return flat


def _partition(nodes: Sequence["Node"], first: int, last: int) -> list[tuple[int, int, "Node"]]:
    """Rows `first..last` cut where nodes start; every row lands in exactly one range.

    A node that starts on the row where the previous one ends stays with it; a comment
    right above a node (no blank row between) stays with that node.
    """
    units: list[_Unit] = []
    for node in nodes:
        row, end, comment = node.start_point.row, _last_row(node), _is_comment(node)
        if row < first or row > last:
            continue
        if units:
            unit = units[-1]
            if row <= unit.last or (unit.comment and row == unit.last + 1):
                if unit.comment and not comment:
                    unit.node, unit.comment = node, False
                unit.last = max(unit.last, end)
                continue
        units.append(_Unit(row, end, node, comment))
    ranges: list[tuple[int, int, Node]] = []
    for i, unit in enumerate(units):
        start = first if i == 0 else unit.start
        end = units[i + 1].start - 1 if i + 1 < len(units) else last
        ranges.append((start, end, unit.node))
    return ranges
