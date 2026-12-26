# Copyright 2026 my-skydive-robo contributors.  Licensed under the Apache License, Version 2.0 (see LICENSE).
# Extends and adapts rua_harness/kernel/worker.py of Fast-RUA (https://github.com/roboterax/Fast-RUA),
# Copyright 2026 RobotEra Team, Apache License 2.0; changed as described below and in NOTICE.
"""Fast-RUA's sandboxed cell worker, running one cell statement by statement.

``exec`` requests whose code starts with NUL carry a JSON header line: ``line`` (0-based line of the
statement in the cell), ``first`` (a new cell begins), ``close`` (the cell is complete: show the value
of its last statement if that was an expression, as Fast-RUA does).  Output, errors, line numbers and
limits are those of an ordinary cell, the CPU limit applying to each statement.
"""
import ast
import linecache
import json
import sys

from rua_harness.kernel import worker as base

MARK = "\x00"


class StreamWorker(base.Worker):
    _lines: list = []
    _value = None

    def run_cell(self, code):
        if not code.startswith(MARK):
            return super().run_cell(code)
        head, _, body = code[1:].partition("\n")
        head = json.loads(head)
        if head.get("first"):
            self.cell_index += 1
            self._lines, self._value = [], None
        index = self.cell_index
        filename = f"<cell {index}>"
        if head.get("close"):
            value, self._value = self._value, None
            self.ns["__shown__"] = value
            out = super().run_cell("if __shown__ is not None: print(repr(__shown__))")
            self.cell_index = index
            self.ns.pop("__shown__", None)
            return out
        self._value = None
        self._lines += ["\n"] * (int(head["line"]) - len(self._lines))
        self._lines += [x if x.endswith("\n") else x + "\n" for x in body.splitlines(True)]
        lines = list(self._lines)
        # the statement keeps its line numbers; the value of an expression is kept, not shown
        self.ns["__keep__"] = self._keep
        return self._run(body, int(head["line"]), filename, lines, index)

    def _keep(self, value):
        self._value = value

    def _run(self, body, line, filename, lines, index):
        parse = ast.parse

        def placed(code, name="<unknown>", mode="exec", **kw):
            linecache.cache[filename] = (1, None, lines, filename)
            tree = parse("\n" * line + body, filename, "exec")
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = tree.body[-1]
                call = ast.Call(ast.Name("__keep__", ast.Load()), [last.value], [])
                tree.body[-1] = ast.Expr(ast.copy_location(call, last))
                tree.body.append(ast.Pass())  # not an expression: nothing is shown
                ast.copy_location(tree.body[-1], last)
                ast.fix_missing_locations(tree)
            return tree

        self.cell_index = index - 1  # run_cell counts it again
        base.ast = _Ast(placed)
        try:
            return super().run_cell(body)
        finally:
            base.ast = ast
            self.cell_index = index


class _Ast:
    """The ``ast`` module as Fast-RUA's worker sees it for one statement: only ``parse`` differs."""

    def __init__(self, parse):
        self.parse = parse

    def __getattr__(self, name):
        return getattr(ast, name)


def main(argv):
    base.Worker = StreamWorker
    base.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
