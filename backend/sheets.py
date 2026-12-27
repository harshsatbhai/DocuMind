"""Spreadsheets for the AI: exact numbers instead of guesses.

Small local models (and big online ones) are unreliable at adding up dozens of rows, so DocuMind
does the arithmetic itself when a spreadsheet is indexed:

  * Formulas without saved results (files written by scripts, or never opened in Excel) are worked
    out here: SUM, SUMIFS, COUNTIFS, AVERAGE, IF, IFERROR, ROUND and the other common functions,
    across sheets. Values are shown with the cell's own format (31.3%, $1,240.75).
  * Each sheet's table is found below any title rows, and notes under it are kept as notes.
  * A "computed by DocuMind" analysis goes with every table: totals, averages, totals per category
    (count, amount, share), category-by-period tables with the change between periods, monthly
    totals for dated rows, and the largest rows. The AI copies these figures into its tables.
"""
from __future__ import annotations

import datetime as _dt
import io
import math
import re
from collections import OrderedDict, defaultdict

import openpyxl
from openpyxl.utils import column_index_from_string, get_column_letter

# --------------------------------------------------------------------------- formulas

class XLError(Exception):
    """An Excel error value such as #DIV/0!."""
    def __init__(self, code="#VALUE!"):
        super().__init__(code)
        self.code = code


_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<str>"(?:[^"]|"")*")
  | (?P<ref>(?:(?:'(?:[^']|'')+'|[A-Za-z_][\w.]*)!)?\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?)
  | (?P<col>(?:(?:'(?:[^']|'')+'|[A-Za-z_][\w.]*)!)?\$?[A-Za-z]{1,3}:\$?[A-Za-z]{1,3})
  | (?P<num>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
  | (?P<func>[A-Za-z_][\w.]*(?=\())
  | (?P<bool>TRUE|FALSE)\b
  | (?P<err>\#(?:DIV/0!|N/A|VALUE!|REF!|NAME\?|NUM!|NULL!))
  | (?P<op><>|<=|>=|[-+*/^&=<>%(),;:])
""", re.X | re.I)


def _tokens(formula: str):
    pos, out = 0, []
    while pos < len(formula):
        m = _TOKEN.match(formula, pos)
        if not m:
            raise XLError("#NAME?")
        pos = m.end()
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group(kind)))
    return out


def _split_ref(text, default_sheet):
    sheet = default_sheet
    if "!" in text:
        sheet, text = text.rsplit("!", 1)
        if sheet.startswith("'"):
            sheet = sheet[1:-1].replace("''", "'")
    return sheet, text.replace("$", "")


def _cell_rc(a1):
    m = re.match(r"([A-Za-z]{1,3})(\d+)$", a1)
    return int(m.group(2)), column_index_from_string(m.group(1).upper())


class _Parser:
    """Formula text -> a small tree: ("num", v) ("str", s) ("ref", sheet, r1, c1, r2, c2)
    ("call", NAME, [args]) ("op", sym, a, b) ("neg", a) ("pct", a)."""

    def __init__(self, formula, sheet):
        self.t = _tokens(formula)
        self.i = 0
        self.sheet = sheet

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if value is not None and (tok[1] or "").upper() != value:
            raise XLError("#NAME?")
        self.i += 1
        return tok

    def parse(self):
        node = self.expr(0)
        if self.i != len(self.t):
            raise XLError("#NAME?")
        return node

    _PREC = {"=": 1, "<>": 1, "<": 1, ">": 1, "<=": 1, ">=": 1, "&": 2, "+": 3, "-": 3, "*": 4, "/": 4, "^": 5}

    def expr(self, min_prec):
        left = self.unary()
        while True:
            kind, val = self.peek()
            if kind != "op" or val not in self._PREC or self._PREC[val] < min_prec:
                return left
            self.take()
            prec = self._PREC[val]
            right = self.expr(prec + (0 if val == "^" else 1))
            left = ("op", val, left, right)

    def unary(self):
        kind, val = self.peek()
        if kind == "op" and val in "+-":
            self.take()
            node = self.unary()
            return ("neg", node) if val == "-" else node
        node = self.atom()
        while self.peek() == ("op", "%"):
            self.take()
            node = ("pct", node)
        return node

    def atom(self):
        kind, val = self.take()
        if kind == "num":
            return ("num", float(val))
        if kind == "str":
            return ("str", val[1:-1].replace('""', '"'))
        if kind == "bool":
            return ("num", 1.0 if val.upper() == "TRUE" else 0.0, "bool")
        if kind == "err":
            return ("err", val)
        if kind == "ref":
            sheet, a1 = _split_ref(val, self.sheet)
            first, _, last = a1.partition(":")
            r1, c1 = _cell_rc(first)
            r2, c2 = _cell_rc(last) if last else (r1, c1)
            return ("ref", sheet, min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2))
        if kind == "col":
            sheet, a1 = _split_ref(val, self.sheet)
            a, b = a1.split(":")
            c1, c2 = column_index_from_string(a.upper()), column_index_from_string(b.upper())
            return ("ref", sheet, 1, min(c1, c2), None, max(c1, c2))
        if kind == "func":
            name = val.upper().replace("_XLFN.", "")
            self.take("(")
            args = []
            if self.peek() != ("op", ")"):
                while True:
                    if self.peek() in (("op", ","), ("op", ";")):
                        args.append(("blank",))
                    else:
                        args.append(self.expr(0))
                    if self.peek() in (("op", ","), ("op", ";")):
                        self.take()
                        continue
                    break
            self.take(")")
            return ("call", name, args)
        if kind == "op" and val == "(":
            node = self.expr(0)
            self.take(")")
            return node
        raise XLError("#NAME?")


def _num(v):
    if isinstance(v, XLError):
        raise v
    if v is None or v == "":
        return 0.0
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (_dt.date, _dt.datetime)):
        return float(_excel_serial(v))
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        raise XLError("#VALUE!")


def _excel_serial(d):
    if isinstance(d, _dt.datetime):
        d0 = _dt.datetime(1899, 12, 30)
        return (d - d0).total_seconds() / 86400
    return (d - _dt.date(1899, 12, 30)).days


def _text(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _truthy(v):
    if isinstance(v, str):
        if v.upper() in ("TRUE", "FALSE"):
            return v.upper() == "TRUE"
        raise XLError("#VALUE!")
    return _num(v) != 0


def _criterion(crit):
    """SUMIF/COUNTIF criteria: 5, "Q2", ">100", "<>Paid", "Acme*"."""
    if isinstance(crit, (int, float)) and not isinstance(crit, bool):
        return lambda v: _is_number(v) and float(v) == float(crit)
    s = _text(crit)
    m = re.match(r"(<=|>=|<>|<|>|=)?(.*)$", s, re.S)
    op, target = m.group(1) or "=", m.group(2)
    try:
        tnum = float(target.replace(",", ""))
    except ValueError:
        tnum = None
    if tnum is not None and op in ("<", ">", "<=", ">="):
        f = {"<": lambda a: a < tnum, ">": lambda a: a > tnum, "<=": lambda a: a <= tnum, ">=": lambda a: a >= tnum}[op]
        return lambda v: _is_number(v) and f(float(v))
    if tnum is not None:
        eq = lambda v: (_is_number(v) and float(v) == tnum) or _text(v).strip().lower() == target.strip().lower()
    elif any(ch in target for ch in "*?"):
        rx = re.compile("^" + re.escape(target).replace(r"\*", ".*").replace(r"\?", ".") + "$", re.I | re.S)
        eq = lambda v: bool(rx.match(_text(v)))
    elif target == "":
        eq = lambda v: v is None or _text(v) == ""
    else:
        eq = lambda v: _text(v).strip().lower() == target.strip().lower()
    return eq if op == "=" else (lambda v: not eq(v)) if op == "<>" else (lambda v: False)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class Workbook:
    """Values for every cell, working out formulas that have no saved result."""

    def __init__(self, formulas: dict, cached: dict):
        self.formulas = formulas      # sheet -> {(r, c): value or "=formula"}
        self.cached = cached          # sheet -> {(r, c): saved value}
        self.memo = {}
        self.busy = set()
        self.sheet_names = {s.lower(): s for s in formulas}
        self.max_row = {s: max((r for r, _ in cells), default=0) for s, cells in formulas.items()}

    def value(self, sheet, r, c):
        sheet = self.sheet_names.get(str(sheet).lower(), sheet)
        key = (sheet, r, c)
        if key in self.memo:
            return self.memo[key]
        saved = self.cached.get(sheet, {}).get((r, c))
        raw = self.formulas.get(sheet, {}).get((r, c))
        if saved is not None or not (isinstance(raw, str) and raw.startswith("=")):
            v = saved if saved is not None else raw
        elif key in self.busy:
            v = XLError("#REF!")       # a circular reference
        else:
            self.busy.add(key)
            try:
                v = self.evaluate(raw[1:], sheet)
            except XLError as e:
                v = e
            except (ZeroDivisionError,):
                v = XLError("#DIV/0!")
            except Exception:
                v = XLError("#VALUE!")
            finally:
                self.busy.discard(key)
        self.memo[key] = v
        return v

    def evaluate(self, formula, sheet):
        tree = _Parser(formula, sheet).parse()
        v = self.ev(tree)
        if isinstance(v, list):
            v = v[0] if v else None
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise XLError("#NUM!")
        return v

    # -- trees
    def cells(self, node):
        """A reference as a flat list of values (row by row)."""
        _, sheet, r1, c1, r2, c2 = node
        if sheet.lower() not in self.sheet_names:
            raise XLError("#REF!")
        real = self.sheet_names[sheet.lower()]
        if r2 is None:
            r2 = self.max_row.get(real, 0)
        return [self.value(real, r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]

    def ev(self, node):
        kind = node[0]
        if kind == "num":
            return True if len(node) > 2 and node[1] else (False if len(node) > 2 else node[1])
        if kind == "str":
            return node[1]
        if kind == "blank":
            return None
        if kind == "err":
            raise XLError(node[1])
        if kind == "ref":
            vals = self.cells(node)
            if len(vals) == 1:
                v = vals[0]
                if isinstance(v, XLError):
                    raise v
                return v
            return vals
        if kind == "neg":
            return -_num(self.scalar(node[1]))
        if kind == "pct":
            return _num(self.scalar(node[1])) / 100
        if kind == "op":
            return self.op(node[1], self.scalar(node[2]), self.scalar(node[3]))
        if kind == "call":
            return self.call(node[1], node[2])
        raise XLError("#NAME?")

    def scalar(self, node):
        v = self.ev(node)
        if isinstance(v, list):
            v = v[0] if v else None
        if isinstance(v, XLError):
            raise v
        return v

    def op(self, sym, a, b):
        if sym == "&":
            return _text(a) + _text(b)
        if sym in ("=", "<>", "<", ">", "<=", ">="):
            if _is_number(a) or _is_number(b) or a is None or b is None:
                try:
                    x, y = _num(a), _num(b)
                except XLError:
                    x, y = _text(a).lower(), _text(b).lower()
            else:
                x, y = _text(a).lower(), _text(b).lower()
            return {"=": x == y, "<>": x != y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y}[sym]
        x, y = _num(a), _num(b)
        if sym == "+":
            return x + y
        if sym == "-":
            return x - y
        if sym == "*":
            return x * y
        if sym == "/":
            if y == 0:
                raise XLError("#DIV/0!")
            return x / y
        if sym == "^":
            return x ** y
        raise XLError("#NAME?")

    def flat(self, args):
        out = []
        for a in args:
            v = self.ev(a)
            out.extend(v if isinstance(v, list) else [v])
        return out

    def nums(self, args, strict_scalars=True):
        out = []
        for a in args:
            v = self.ev(a)
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, XLError):
                        raise x
                    if _is_number(x):
                        out.append(float(x))
            elif v is not None:
                out.append(_num(v))
        return out

    def _ifs(self, args, target_first):
        """SUMIFS/AVERAGEIFS/MINIFS/MAXIFS (target first) and COUNTIFS: (values, keep mask)."""
        target = self.ev(args[0]) if target_first else None
        pairs = args[1:] if target_first else args
        mask = None
        for i in range(0, len(pairs) - 1, 2):
            rng = self.ev(pairs[i])
            rng = rng if isinstance(rng, list) else [rng]
            test = _criterion(self.scalar(pairs[i + 1]))
            m = [test(v) for v in rng]
            mask = m if mask is None else [x and y for x, y in zip(mask, m)]
        if target_first:
            target = target if isinstance(target, list) else [target]
            return [t for t, k in zip(target, mask or []) if k]
        return mask or []

    def call(self, name, args):
        if name == "IF":
            cond = _truthy(self.scalar(args[0]))
            if cond:
                return self.scalar(args[1]) if len(args) > 1 else True
            return self.scalar(args[2]) if len(args) > 2 else False
        if name == "IFERROR":
            try:
                return self.scalar(args[0])
            except (XLError, ZeroDivisionError):
                return self.scalar(args[1])
        if name == "IFS":
            for i in range(0, len(args) - 1, 2):
                if _truthy(self.scalar(args[i])):
                    return self.scalar(args[i + 1])
            raise XLError("#N/A")
        if name == "SUM":
            return sum(self.nums(args))
        if name in ("AVERAGE", "MEAN"):
            n = self.nums(args)
            if not n:
                raise XLError("#DIV/0!")
            return sum(n) / len(n)
        if name == "MIN":
            n = self.nums(args)
            return min(n) if n else 0.0
        if name == "MAX":
            n = self.nums(args)
            return max(n) if n else 0.0
        if name == "COUNT":
            return float(sum(1 for v in self.flat(args) if _is_number(v)))
        if name == "COUNTA":
            return float(sum(1 for v in self.flat(args) if v is not None and v != ""))
        if name == "COUNTBLANK":
            return float(sum(1 for v in self.flat(args) if v is None or v == ""))
        if name in ("SUMIF", "AVERAGEIF"):
            rng = self.ev(args[0]); rng = rng if isinstance(rng, list) else [rng]
            target = self.ev(args[2]) if len(args) > 2 else rng
            target = target if isinstance(target, list) else [target]
            test = _criterion(self.scalar(args[1]))
            vals = [float(t) for v, t in zip(rng, target) if test(v) and _is_number(t)]
            if name == "SUMIF":
                return sum(vals)
            if not vals:
                raise XLError("#DIV/0!")
            return sum(vals) / len(vals)
        if name == "COUNTIF":
            rng = self.ev(args[0]); rng = rng if isinstance(rng, list) else [rng]
            test = _criterion(self.scalar(args[1]))
            return float(sum(1 for v in rng if test(v)))
        if name in ("SUMIFS", "AVERAGEIFS", "MINIFS", "MAXIFS"):
            vals = [float(v) for v in self._ifs(args, True) if _is_number(v)]
            if name == "SUMIFS":
                return sum(vals)
            if name == "AVERAGEIFS":
                if not vals:
                    raise XLError("#DIV/0!")
                return sum(vals) / len(vals)
            return (min(vals) if name == "MINIFS" else max(vals)) if vals else 0.0
        if name == "COUNTIFS":
            return float(sum(1 for k in self._ifs(args, False) if k))
        if name == "SUMPRODUCT":
            lists = [self.ev(a) for a in args]
            lists = [l if isinstance(l, list) else [l] for l in lists]
            total = 0.0
            for row in zip(*lists):
                p = 1.0
                for v in row:
                    p *= _num(v) if not isinstance(v, str) else 0.0
                total += p
            return total
        if name in ("ROUND", "ROUNDUP", "ROUNDDOWN"):
            x = _num(self.scalar(args[0]))
            d = int(_num(self.scalar(args[1]))) if len(args) > 1 else 0
            f = 10 ** d
            if name == "ROUND":
                return math.floor(abs(x) * f + 0.5) / f * (1 if x >= 0 else -1)
            if name == "ROUNDUP":
                return math.ceil(abs(x) * f) / f * (1 if x >= 0 else -1)
            return math.floor(abs(x) * f) / f * (1 if x >= 0 else -1)
        if name == "ABS":
            return abs(_num(self.scalar(args[0])))
        if name == "INT":
            return float(math.floor(_num(self.scalar(args[0]))))
        if name == "SQRT":
            return math.sqrt(_num(self.scalar(args[0])))
        if name == "POWER":
            return _num(self.scalar(args[0])) ** _num(self.scalar(args[1]))
        if name == "MOD":
            return _num(self.scalar(args[0])) % _num(self.scalar(args[1]))
        if name == "AND":
            return all(_truthy(v) for v in self.flat(args) if v is not None)
        if name == "OR":
            return any(_truthy(v) for v in self.flat(args) if v is not None)
        if name == "NOT":
            return not _truthy(self.scalar(args[0]))
        if name in ("CONCAT", "CONCATENATE"):
            return "".join(_text(v) for v in self.flat(args))
        if name == "UPPER":
            return _text(self.scalar(args[0])).upper()
        if name == "LOWER":
            return _text(self.scalar(args[0])).lower()
        if name == "TRIM":
            return " ".join(_text(self.scalar(args[0])).split())
        if name == "LEN":
            return float(len(_text(self.scalar(args[0]))))
        if name == "LEFT":
            n = int(_num(self.scalar(args[1]))) if len(args) > 1 else 1
            return _text(self.scalar(args[0]))[:n]
        if name == "RIGHT":
            n = int(_num(self.scalar(args[1]))) if len(args) > 1 else 1
            return _text(self.scalar(args[0]))[-n:] if n else ""
        if name == "TEXT":
            return _text(self.scalar(args[0]))
        if name == "VALUE":
            return _num(self.scalar(args[0]))
        if name in ("TRUE", "FALSE"):
            return name == "TRUE"
        if name == "NA":
            raise XLError("#N/A")
        raise XLError("#NAME?")


def _error_text(v):
    return v.code if isinstance(v, XLError) else v


# --------------------------------------------------------------------------- values as shown

_CURRENCY = (("$", "$"), ("€", "€"), ("£", "£"), ("₹", "₹"), ("¥", "¥"))


def show(value, fmt: str = "") -> str:
    """A cell value as Excel shows it, roughly: 31.3%, $1,240.75, 2026-04-12."""
    if value is None:
        return ""
    if isinstance(value, XLError):
        return value.code
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, _dt.datetime):
        return value.strftime("%Y-%m-%d") if (value.hour, value.minute, value.second) == (0, 0, 0) else value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, (int, float)):
        code = (fmt or "General").split(";")[0]
        if "%" in code:
            m = re.search(r"\.(0+)%", code)
            return f"{value * 100:,.{len(m.group(1)) if m else 0}f}%"
        symbol = next((s for k, s in _CURRENCY if k in code), "")
        m = re.search(r"\.(0+)", code)
        if m:
            text = f"{value:,.{len(m.group(1))}f}" if ("," in code or symbol) else f"{value:.{len(m.group(1))}f}"
        elif code not in ("General", "@") and re.search(r"[0#]", code):
            text = f"{value:,.0f}" if "," in code else f"{value:.0f}"
        else:
            v = round(float(value), 10)
            text = str(int(v)) if v.is_integer() else f"{v:g}" if abs(v) < 1e15 else str(v)
        if symbol:
            text = ("-" + symbol + text[1:]) if text.startswith("-") else symbol + text
        return text
    return str(value).strip()


# --------------------------------------------------------------------------- reading a workbook

def read_xlsx(file_bytes: bytes):
    """[(sheet name, [[(raw value, shown text), ...] per row])], formulas worked out."""
    cached_wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=True)
    formula_wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=False, read_only=True)
    formulas, cached, formats, order = {}, {}, {}, []
    need_eval = False
    for ws in cached_wb.worksheets:
        order.append(ws.title)
        cells, fmts = {}, {}
        for row in ws.iter_rows():
            for cell in row:
                if getattr(cell, "value", None) is not None:
                    cells[(cell.row, cell.column)] = cell.value
                fmt = getattr(cell, "number_format", None)
                if fmt and fmt != "General":
                    fmts[(cell.row, cell.column)] = fmt
        cached[ws.title], formats[ws.title] = cells, fmts
    for ws in formula_wb.worksheets:
        cells = {}
        for row in ws.iter_rows():
            for cell in row:
                v = getattr(cell, "value", None)
                if v is None:
                    continue
                if not isinstance(v, (str, int, float, bool, _dt.date, _dt.datetime)):
                    v = str(v)          # e.g. array formulas: keep their text
                cells[(cell.row, cell.column)] = v
                if isinstance(v, str) and v.startswith("=") and (cell.row, cell.column) not in cached.get(ws.title, {}):
                    need_eval = True
        formulas[ws.title] = cells
    cached_wb.close(); formula_wb.close()
    book = Workbook(formulas, cached) if need_eval else None
    sheets = []
    for name in order:
        keys = set(cached[name]) | set(formulas.get(name, {}))
        if not keys:
            continue
        max_r = max(r for r, _ in keys)
        max_c = max(c for _, c in keys)
        grid = []
        for r in range(1, max_r + 1):
            row = []
            for c in range(1, max_c + 1):
                v = book.value(name, r, c) if book else cached[name].get((r, c))
                row.append((_error_text(v) if isinstance(v, XLError) else v, show(v, formats[name].get((r, c), ""))))
            grid.append(row)
        sheets.append((name, grid))
    return sheets


def rows_from_frame(df) -> list:
    """A pandas table (CSV, TSV) as rows of (raw, shown), header first."""
    import pandas as pd
    rows = [[(str(c), str(c)) for c in df.columns]]
    for rec in df.itertuples(index=False):
        row = []
        for v in rec:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                row.append((None, ""))
            else:
                if hasattr(v, "item"):
                    v = v.item()
                if isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
                row.append((v, show(v)))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- the table in a sheet

class Table:
    def __init__(self, title, header, rows, notes):
        self.title = title        # text above the header ("Spend by Category and Quarter (FY2026)")
        self.header = header      # column names
        self.rows = rows          # [[(raw, shown)]] data rows only
        self.notes = notes        # text under the table


def _filled(row):
    return [i for i, (raw, shown) in enumerate(row) if shown != ""]


def find_table(grid) -> Table | None:
    rows = [r for r in grid if _filled(r)]
    if not rows:
        return None
    width = max(len(_filled(r)) for r in rows)
    head_at = 0
    for i, r in enumerate(rows[:15]):
        cells = _filled(r)
        texts = [j for j in cells if isinstance(r[j][0], str) and not _looks_number(r[j][0])]
        if len(cells) >= max(2, math.ceil(width * 0.5)) and len(texts) >= max(2, len(cells) * 0.6):
            head_at = i
            break
    else:
        head_at = 0 if len(_filled(rows[0])) > 1 else min(1, len(rows) - 1)
    title = [" ".join(s for _, s in r if s) for r in rows[:head_at]]
    head = rows[head_at]
    used = sorted({j for r in rows[head_at:] for j in _filled(r)})
    names, seen = [], {}
    for j in used:
        name = head[j][1].strip() if j < len(head) and head[j][1] else f"Column {get_column_letter(j + 1)}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
        names.append(name)
    body, notes = [], []
    data_width = len(used)
    for r in rows[head_at + 1:]:
        cells = [r[j] if j < len(r) else (None, "") for j in used]
        filled = [c for c in cells if c[1] != ""]
        # a lone long sentence under the table is a note, not a row
        if len(filled) == 1 and data_width > 2 and len(filled[0][1]) > 40 and cells[0][1] == filled[0][1]:
            notes.append(filled[0][1])
            continue
        if notes:            # rows after a note: keep them as notes too (another small block)
            notes.append(" | ".join(c[1] for c in filled))
            continue
        body.append(cells)
    return Table(title, names, body, notes)


def _looks_number(s):
    return bool(re.fullmatch(r"\s*[-+(]?[$€£₹¥]?\s*[\d,]*\.?\d+\s*%?\)?\s*", str(s)))


# --------------------------------------------------------------------------- the analysis

_MONEY_NAME = re.compile(r"amount|total|cost|price|value|revenue|sales|spend|expense|fee|salary|pay|usd|inr|eur|gbp|budget|income|profit|balance|\$|₹|€|£", re.I)
_ID_NAME = re.compile(r"(^|\W)(id|ids|#|no\.?|number|code|ref|reference|invoice|po|sku|zip|phone|year)(\W|$)", re.I)
_PERIOD_NAME = re.compile(r"quarter|qtr|month|year|period|fy|half|week|status|stage|phase", re.I)
_TIME_NAME = re.compile(r"quarter|qtr|month|year|period|fy|half|week", re.I)
_TOTAL_LABEL = re.compile(r"^\s*(grand\s+)?(sub)?totals?\b", re.I)


def _to_number(raw, shown):
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return None if (isinstance(raw, float) and math.isnan(raw)) else float(raw)
    if isinstance(raw, str):
        s = raw.strip()
        neg = s.startswith("(") and s.endswith(")")
        s = re.sub(r"[,$€£₹¥\s()]", "", s)
        pct = s.endswith("%")
        s = s.rstrip("%")
        try:
            v = float(s)
        except ValueError:
            return None
        v = -v if neg else v
        return v / 100 if pct else v
    return None


def _to_date(raw):
    if isinstance(raw, _dt.datetime):
        return raw.date()
    if isinstance(raw, _dt.date):
        return raw
    if isinstance(raw, str):
        m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T].*)?", raw)
        if m:
            try:
                return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                return None
    return None


class _Col:
    def __init__(self, name, cells):
        self.name = name
        self.cells = cells
        self.kind = "text"
        self.money = ""
        self.pct = False
        self.decimals = 0


def _profile(table: Table):
    cols = []
    for j, name in enumerate(table.header):
        cells = [r[j] for r in table.rows]
        col = _Col(name, cells)
        present = [c for c in cells if c[1] != ""]
        if not present:
            col.kind = "empty"
            cols.append(col)
            continue
        nums = [_to_number(*c) for c in present]
        dates = [_to_date(c[0]) for c in present]
        if sum(d is not None for d in dates) >= 0.8 * len(present):
            col.kind = "date"
        elif sum(n is not None for n in nums) >= 0.8 * len(present):
            col.kind = "number"
            shown = " ".join(c[1] for c in present[:50])
            col.pct = "%" in shown
            sym = next((s for _, s in _CURRENCY if s in shown), "")
            if not sym and re.search(r"usd|\$", name, re.I):
                sym = "$"
            elif not sym and re.search(r"inr|₹|rupee", name, re.I):
                sym = "₹"
            elif not sym and re.search(r"eur|€", name, re.I):
                sym = "€"
            elif not sym and re.search(r"gbp|£", name, re.I):
                sym = "£"
            col.money = sym
            vals = [n for n in nums if n is not None]
            col.decimals = 2 if any(abs(v - round(v)) > 1e-9 for v in vals) else 0
            if _ID_NAME.search(name) and not _MONEY_NAME.search(name):
                col.kind = "id-number"
            elif vals and all(float(v).is_integer() and 1900 <= v <= 2100 for v in vals) and re.search(r"year|fy", name, re.I):
                col.kind = "year"
        else:
            values = [c[1].strip() for c in present]
            distinct = len(set(v.lower() for v in values))
            avg_len = sum(len(v) for v in values) / len(values)
            if distinct == len(values) and len(values) > 1:
                col.kind = "label"            # one per row: names, invoice numbers, descriptions
            elif distinct <= max(2, min(30, int(len(values) * 0.7))) and avg_len <= 40:
                col.kind = "category"
            else:
                col.kind = "text"
        cols.append(col)
    return cols


def _fmt(col, v, pct_of=False):
    if v is None:
        return "—"
    if col is not None and col.pct and not pct_of:
        return f"{v * 100:,.1f}%"
    decimals = col.decimals if col is not None else (2 if abs(v - round(v)) > 1e-9 else 0)
    text = f"{abs(v):,.{decimals}f}"
    sym = col.money if col is not None else ""
    return ("-" if v < 0 else "") + sym + text


def _change(col, a, b):
    d = b - a
    sign = "+" if d > 0 else ("-" if d < 0 else "")
    amount = sign + (col.money if col else "") + f"{abs(d):,.{col.decimals if col else 0}f}"
    if col and col.pct:
        amount = f"{sign}{abs(d) * 100:,.1f} pts"
    pct = "—" if a == 0 else f"{'+' if d > 0 else ''}{d / abs(a) * 100:,.1f}%"
    return amount, pct


def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _period_order(values):
    """Sort period labels sensibly: Q1 < Q2, Jan < Feb, 2025 < 2026, otherwise as first seen."""
    months = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

    def key(v):
        s = v.lower()
        nums = [int(x) for x in re.findall(r"\d+", s)]
        m = next((i for k, i in months.items() if s.startswith(k)), None)
        if m is not None:
            return (0, nums[-1] if nums and nums[-1] > 31 else 0, m)
        if nums:
            # "Q3 FY2026": year first, then quarter
            year = max(nums) if max(nums) > 31 else 0
            small = [n for n in nums if n <= 31]
            return (1, year, small[0] if small else 0)
        return (2, 0, 0)
    try:
        return sorted(values, key=key)
    except Exception:
        return list(values)


def analyse(table: Table, max_chars: int = 2800) -> list[str]:
    """Text blocks with exact figures for the table (each block at most ~max_chars)."""
    if not table.rows:
        return []
    cols = _profile(table)
    by_name = {c.name: c for c in cols}
    label_col = next((c for c in cols if c.kind in ("label", "category", "text")), None)
    rows = list(range(len(table.rows)))
    total_rows = [i for i in rows if label_col and _TOTAL_LABEL.match(table.rows[i][cols.index(label_col)][1] or "")]
    data = [i for i in rows if i not in total_rows]
    if not data:
        return []
    numbers = [c for c in cols if c.kind == "number"]
    money_first = sorted(numbers, key=lambda c: (not (_MONEY_NAME.search(c.name) or c.money), c.pct))
    main = [c for c in money_first if not c.pct][:3] or money_first[:2]
    cats = [c for c in cols if c.kind == "category"]
    dates = [c for c in cols if c.kind == "date"]

    def val(col, i):
        return _to_number(*col.cells[i]) if col.cells[i][1] != "" else None

    blocks = []
    lines = [f"Rows of data: {len(data)}" + (f" (plus the sheet's own total row{'s' if len(total_rows) > 1 else ''}, left out of these figures)" if total_rows else "")]
    kinds = {"number": "numbers", "date": "dates", "category": "categories", "label": "one value per row",
             "text": "text", "year": "years", "id-number": "ID numbers", "empty": "empty"}
    lines.append("Columns: " + "; ".join(f"{c.name} ({kinds[c.kind]})" for c in cols))
    for c in numbers:
        vals = [v for v in (val(c, i) for i in data) if v is not None]
        if not vals:
            continue
        if c.pct:
            lines.append(f"{c.name}: average {_fmt(c, sum(vals) / len(vals))}, lowest {_fmt(c, min(vals))}, highest {_fmt(c, max(vals))}")
        else:
            lines.append(f"{c.name}: total {_fmt(c, sum(vals))}, average {_fmt(c, sum(vals) / len(vals))}, "
                         f"lowest {_fmt(c, min(vals))}, highest {_fmt(c, max(vals))}, values {len(vals)}")
    for c in dates:
        ds = sorted(d for d in (_to_date(c.cells[i][0]) for i in data) if d)
        if ds:
            lines.append(f"{c.name}: from {ds[0].isoformat()} to {ds[-1].isoformat()}")
    for c in cats:
        counts = OrderedDict()
        for i in data:
            k = c.cells[i][1].strip()
            if k:
                counts[k] = counts.get(k, 0) + 1
        if len(counts) <= 12:
            lines.append(f"{c.name}: " + ", ".join(f"{k} ({n} row{'s' if n != 1 else ''})" for k, n in counts.items()))
        else:
            lines.append(f"{c.name}: {len(counts)} different values")
    blocks.append("\n".join(lines))

    # totals per category
    for c in cats[:4]:
        groups = OrderedDict()
        for i in data:
            k = c.cells[i][1].strip() or "(blank)"
            groups.setdefault(k, []).append(i)
        if len(groups) < 2 or len(groups) > 30:
            continue
        for m in main[:2]:
            sums = {k: sum(v for v in (val(m, i) for i in ids) if v is not None) for k, ids in groups.items()}
            grand = sum(sums.values())
            order = sorted(groups, key=lambda k: -sums[k])
            body = [[k, len(groups[k]), _fmt(m, sums[k]), f"{sums[k] / grand * 100:.1f}%" if grand else "—"] for k in order]
            body.append(["Total", sum(len(v) for v in groups.values()), _fmt(m, grand), "100%" if grand else "—"])
            blocks.append(f"{m.name} by {c.name}:\n" + _md([c.name, "Rows", m.name, "Share"], body))

    # category x period (e.g. Category by Fiscal Quarter, Payment Status by Fiscal Quarter)
    periods = [c for c in cats if (len({x[1] for x in c.cells if x[1]}) <= 6)
               and (_PERIOD_NAME.search(c.name) or all(re.search(r"\d", x[1]) for x in c.cells if x[1]))]
    done_pairs = 0
    for p in periods:
        pvals = _period_order(list(OrderedDict.fromkeys(table.rows[i][cols.index(p)][1].strip() for i in data if table.rows[i][cols.index(p)][1].strip())))
        if len(pvals) < 2:
            continue
        is_time = bool(_TIME_NAME.search(p.name)) or all(re.search(r"\d", v) for v in pvals)
        for c in cats:
            if c is p or done_pairs >= 4:
                continue
            keys = list(OrderedDict.fromkeys(c.cells[i][1].strip() or "(blank)" for i in data))
            if len(keys) < 2 or len(keys) > 30:
                continue
            m = main[0] if main else None
            if m is not None:      # biggest first
                weight = defaultdict(float)
                for i in data:
                    v = val(m, i)
                    if v is not None:
                        weight[c.cells[i][1].strip() or "(blank)"] += v
                keys.sort(key=lambda k: -weight[k])
            cell = defaultdict(float)
            count = defaultdict(int)
            for i in data:
                k = c.cells[i][1].strip() or "(blank)"
                pv = p.cells[i][1].strip()
                if not pv:
                    continue
                count[(k, pv)] += 1
                if m is not None:
                    v = val(m, i)
                    if v is not None:
                        cell[(k, pv)] += v
            if m is not None:
                header = [c.name] + [f"{pv} {m.name}" for pv in pvals]
                body = []
                for k in keys:
                    row = [k] + [_fmt(m, cell[(k, pv)]) for pv in pvals]
                    if is_time and len(pvals) == 2:
                        amount, pct = _change(m, cell[(k, pvals[0])], cell[(k, pvals[1])])
                        row += [amount, pct]
                    body.append(row)
                totals = [sum(cell[(k, pv)] for k in keys) for pv in pvals]
                trow = ["Total"] + [_fmt(m, t) for t in totals]
                if is_time and len(pvals) == 2:
                    header += ["Change", "Change %"]
                    trow += list(_change(m, totals[0], totals[1]))
                body.append(trow)
                blocks.append(f"{m.name} by {c.name} and {p.name}:\n" + _md(header, body))
            if len(keys) <= 10:
                header = [c.name] + [f"{pv} rows" for pv in pvals] + ["All rows"]
                body = [[k] + [count[(k, pv)] for pv in pvals] + [sum(count[(k, pv)] for pv in pvals)] for k in keys]
                body.append(["Total"] + [sum(count[(k, pv)] for k in keys) for pv in pvals] + [sum(count.values())])
                blocks.append(f"Number of rows by {c.name} and {p.name}:\n" + _md(header, body))
            done_pairs += 1

    # months, for dated rows without a period column
    if dates and main and not periods:
        d = dates[0]
        m = main[0]
        months = OrderedDict()
        for i in data:
            day = _to_date(d.cells[i][0])
            v = val(m, i)
            if day is None or v is None:
                continue
            key = day.strftime("%Y-%m")
            months.setdefault(key, [0, 0.0])
            months[key][0] += 1
            months[key][1] += v
        if 2 <= len(months) <= 36:
            body = [[k, n, _fmt(m, s)] for k, (n, s) in sorted(months.items())]
            blocks.append(f"{m.name} by month of {d.name}:\n" + _md(["Month", "Rows", m.name], body))

    # the largest rows
    if main and len(data) > 8:
        m = main[0]
        ident = [c for c in cols if c.kind in ("label", "category", "id-number", "date")][:3]
        ranked = sorted((i for i in data if val(m, i) is not None), key=lambda i: -val(m, i))[:5]
        if ranked:
            header = [c.name for c in ident] + [m.name]
            body = [[c.cells[i][1] for c in ident] + [_fmt(m, val(m, i))] for i in ranked]
            blocks.append(f"Largest rows by {m.name}:\n" + _md(header, body))

    # rows the sheet itself totals: check them against the data
    if total_rows and numbers:
        checks = []
        for i in total_rows:
            for c in numbers:
                shown = c.cells[i][1]
                if shown:
                    checks.append(f"{table.rows[i][cols.index(label_col)][1]} {c.name}: {shown}")
        if checks:
            blocks.append("The sheet's own total row: " + "; ".join(checks))

    # pack into chunks of reasonable size
    out, buf = [], ""
    for b in blocks:
        if buf and len(buf) + len(b) + 2 > max_chars:
            out.append(buf)
            buf = ""
        buf = (buf + "\n\n" + b) if buf else b
    if buf:
        out.append(buf)
    return out
