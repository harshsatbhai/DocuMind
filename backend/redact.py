"""Hide secrets from online AI.

With online AI (NVIDIA), every piece of text that leaves the computer (chunks to embed, the
question, the excerpts sent for an answer) first goes through redact(). Passwords, API keys,
tokens, private keys and card numbers are replaced with placeholders such as

    [STRIPE_SECRET_KEY_k7f2a9 live, ending mPq3]
    [PASSWORD_3c19d0]
    [CARD_9b2e41 Visa, ending 4242]

The stored documents keep the real text; offline AI never goes through this.

Placeholders are stable: the same secret always gets the same code (an HMAC of the value with a
key that never leaves this computer), different secrets get different codes. So the same key in
two files is recognisably the same, embeddings stay consistent, and nothing has to be stored to
keep them consistent. The code can't be turned back into the secret.

The answer comes back with placeholders. restore() turns them into a masked form
("Stripe live secret key ••••mPq3") or, if the user chose so in Settings, the real value. Only
secrets that were in this request's text can be restored, from the Redactor that hid them.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import os
import re
import secrets as _secrets
import threading
from pathlib import Path

_key_lock = threading.Lock()
_KEY: bytes | None = None


def _hmac_key() -> bytes:
    """A random key per installation (desktop: kept in the data folder), so codes are stable."""
    global _KEY
    with _key_lock:
        if _KEY is not None:
            return _KEY
        env = os.environ.get("DOCUMIND_REDACT_KEY")
        if env:
            _KEY = hashlib.sha256(env.encode()).digest()
            return _KEY
        try:
            from .appdata import DESKTOP, data_dir
            if DESKTOP:
                path = Path(data_dir()) / "redact.key"
                if path.exists() and len(path.read_bytes()) >= 32:
                    _KEY = path.read_bytes()[:32]
                else:
                    _KEY = _secrets.token_bytes(32)
                    path.write_bytes(_KEY)
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
                return _KEY
        except Exception:
            pass
        _KEY = _secrets.token_bytes(32)
        return _KEY


def _code(value: str) -> str:
    return hmac.new(_hmac_key(), value.encode(), hashlib.sha256).hexdigest()[:6]


# ---------------------------------------------------------------------------
# Detectors. Each returns (start, end, kind, details) for the part of the text to hide.
# Order matters: specific formats first; overlapping later matches are ignored.
# ---------------------------------------------------------------------------
_B = r"(?<![A-Za-z0-9_\-])"   # not in the middle of a longer token
_E = r"(?![A-Za-z0-9_\-])"

# (kind, label, regex, details function)
_KNOWN = [
    ("PRIVATE_KEY", "private key",
     r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|\Z)", None),
    ("PRIVATE_KEY", "private key",   # the end of a key block that a chunk boundary cut off
     r"\A[\s\S]{0,5000}?-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----", None),
    ("STRIPE_SECRET_KEY", "Stripe secret key", _B + r"sk_(live|test)_[0-9A-Za-z]{16,}" + _E, lambda m: m.group(1)),
    ("STRIPE_RESTRICTED_KEY", "Stripe restricted key", _B + r"rk_(live|test)_[0-9A-Za-z]{16,}" + _E, lambda m: m.group(1)),
    ("STRIPE_WEBHOOK_SECRET", "Stripe webhook secret", _B + r"whsec_[0-9A-Za-z]{20,}" + _E, None),
    ("ANTHROPIC_KEY", "Anthropic API key", _B + r"sk-ant-[A-Za-z0-9_\-]{20,}" + _E, None),
    ("OPENAI_KEY", "OpenAI API key", _B + r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}" + _E, None),
    ("NVIDIA_KEY", "NVIDIA API key", _B + r"nvapi-[A-Za-z0-9_\-]{20,}" + _E, None),
    ("AWS_ACCESS_KEY", "AWS access key", _B + r"(?:AKIA|ASIA)[0-9A-Z]{16}" + _E, None),
    ("GITHUB_TOKEN", "GitHub token", _B + r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})" + _E, None),
    ("GITLAB_TOKEN", "GitLab token", _B + r"glpat-[A-Za-z0-9_\-]{20,}" + _E, None),
    ("GOOGLE_API_KEY", "Google API key", _B + r"AIza[0-9A-Za-z_\-]{35}" + _E, None),
    ("SLACK_TOKEN", "Slack token", _B + r"xox[abposr]-[A-Za-z0-9\-]{10,}" + _E, None),
    ("SLACK_WEBHOOK", "Slack webhook", r"https://hooks\.slack\.com/services/[A-Za-z0-9/_\-]{20,}", None),
    ("HUGGINGFACE_TOKEN", "Hugging Face token", _B + r"hf_[A-Za-z0-9]{30,}" + _E, None),
    ("SENDGRID_KEY", "SendGrid API key", _B + r"SG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{20,}" + _E, None),
    ("TWILIO_KEY", "Twilio API key", _B + r"SK[0-9a-f]{32}" + _E, None),
    ("NPM_TOKEN", "npm token", _B + r"npm_[A-Za-z0-9]{36}" + _E, None),
    ("JWT", "JWT token", _B + r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}" + _E, None),
]
_KNOWN = [(k, l, re.compile(p), d) for k, l, p, d in _KNOWN]

# Passwords inside links: scheme://user:PASSWORD@host
_URL_PASSWORD = re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:([^\s@/]{1,200})@[^\s/]+", re.I)

# A keyword, then : or =, then the value (env files, YAML, JSON, code, INI).
_PASSWORD_WORDS = r"password|passwd|passphrase|passcode|pwd|pass|pin|db_pass|db_password|admin_password|root_password"
_SECRET_WORDS = (r"secret|client_secret|secret_key|api[_\-]?key|apikey|access[_\-]?key|access[_\-]?token|auth[_\-]?token|"
                 r"refresh[_\-]?token|bearer[_\-]?token|private[_\-]?key|token|credentials?|aws_secret_access_key|"
                 r"encryption[_\-]?key|signing[_\-]?key|webhook[_\-]?secret|session[_\-]?secret|jwt[_\-]?secret")
_ASSIGN = re.compile(
    r"(?i)(?P<name>[A-Za-z0-9_.\-]*?(?P<word>" + _PASSWORD_WORDS + "|" + _SECRET_WORDS + r"))[\"']?\s*(?::|=|=>|:=)\s*"
    r"(?P<q>[\"'`]?)(?P<value>[^\s\"'`,;}{\]\[)(<>]{3,300})(?P=q)")
# In sentences: "my password is Blue-Falcon-82". The value must contain a digit or symbol, so
# "the password is required" or "password is at least 12 characters" are left alone.
_PROSE_PASSWORD = re.compile(
    r"(?i)\b(?:password|passwd|passphrase|passcode|pin)\s+(?:is|was|=|:)\s*[\"'“‘]?"
    r"(?P<value>[^\s\"'”’]{4,100}?)[\"'”’]?(?=[.,;!?)]*(?:\s|$))")
_BEARER = re.compile(r"(?i)\b(?:authorization\s*:\s*)?bearer\s+([A-Za-z0-9_\-.=]{16,})")

# Values that are clearly not secrets: empty, references to other places, examples.
_NOT_SECRET = re.compile(
    r"(?i)^(?:null|none|nil|true|false|undefined|empty|required|optional|string|str|int|bool|password|secret|token|"
    r"x+|\*+|•+|\.+|-+|_+|changeme_placeholder|your[_\-\s].*|<.*>|\$\{.*\}|\$[A-Z_][A-Z0-9_]*|\{\{.*\}\}|%\(.*\)s|"
    r"process\.env\..*|os\.environ.*|os\.getenv.*|env\(.*|getenv.*|settings\..*|config\..*|self\..*|"
    r"\[[A-Z_]+_[0-9a-f]{6}.*)$")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_CARD = re.compile(r"(?<![\d\-])(?:\d[ \-]?){12,18}\d(?![\d\-])")
_CARD_BRANDS = [("Visa", r"4"), ("Mastercard", r"5[1-5]|2[2-7]"), ("American Express", r"3[47]"),
                ("Discover", r"6(?:011|5)"), ("RuPay", r"60|65|81|82|508"), ("JCB", r"35"), ("Diners Club", r"3(?:0[0-5]|[68])")]


def _card_brand(digits: str):
    for name, prefix in _CARD_BRANDS:
        if re.match(prefix, digits):
            return name
    return None


def find(text: str):
    """All secrets in text: list of (start, end, kind, label, value, extra) without overlaps."""
    hits = []

    def add(start, end, kind, label, value, extra=""):
        if any(start < e and end > s for s, e, *_ in hits):
            return
        hits.append((start, end, kind, label, value, extra))

    for kind, label, rx, details in _KNOWN:
        for m in rx.finditer(text):
            add(m.start(), m.end(), kind, label, m.group(0), details(m) if details else "")
    for m in _URL_PASSWORD.finditer(text):
        value = m.group(1)
        if not _NOT_SECRET.match(value):
            add(m.start(1), m.end(1), "PASSWORD", "password", value)
    for m in _PROSE_PASSWORD.finditer(text):
        value = m.group("value")
        if re.search(r"[\d\W_]", value) and not _NOT_SECRET.match(value):
            add(m.start("value"), m.end("value"), "PASSWORD", "password", value)
    for m in _BEARER.finditer(text):
        add(m.start(1), m.end(1), "TOKEN", "token", m.group(1))
    for m in _ASSIGN.finditer(text):
        value, word = m.group("value"), m.group("word").lower()
        if _NOT_SECRET.match(value):
            continue
        is_password = re.fullmatch(_PASSWORD_WORDS, word) is not None
        if not is_password:
            # API keys and tokens are long; short values next to "token" are usually words or numbers.
            if len(value) < 12 or not re.search(r"\d", value) and not re.search(r"[A-Z].*[a-z]|[a-z].*[A-Z]", value):
                continue
        elif len(value) < 4:
            continue
        elif re.fullmatch(r"[A-Za-z]+", value) and re.match(r"[ \t]+[A-Za-z]{2,}", text[m.end():]):
            continue  # prose, e.g. "Password: reset it from the login page"
        add(m.start("value"), m.end("value"), "PASSWORD" if is_password else "SECRET",
            "password" if is_password else "secret", value)
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits) and len(set(digits)) > 2:
            brand = _card_brand(digits)
            if brand:
                add(m.start(), m.end(), "CARD", f"{brand} card", m.group(0), brand)
    return sorted(hits)


class Redactor:
    """Hides secrets in text and remembers them, so placeholders in the answer can be restored."""

    def __init__(self):
        self.found = {}  # code -> {"kind", "label", "value", "extra", "placeholder"}

    def redact(self, text: str) -> str:
        if not text:
            return text
        out, last = [], 0
        for start, end, kind, label, value, extra in find(text):
            code = _code(value)
            ending = re.sub(r"[\s\-]", "", value)[-4:]
            desc = []
            if extra:
                desc.append(extra)
            if kind not in ("PASSWORD", "PRIVATE_KEY", "SECRET", "TOKEN") and len(ending) == 4:
                desc.append(f"ending {ending}")
            placeholder = f"[{kind}_{code}" + (" " + ", ".join(desc) if desc else "") + "]"
            self.found[code] = {"kind": kind, "label": label, "value": value, "extra": extra,
                                "ending": ending, "placeholder": placeholder}
            out.append(text[last:start])
            out.append(placeholder)
            last = end
        out.append(text[last:])
        return "".join(out)

    @property
    def count(self) -> int:
        return len(self.found)

    # The public start of each key format, kept when masking: "sk_live_••••mPq3", like the
    # services' own dashboards show keys.
    _PREFIX = re.compile(r"^(?:sk_(?:live|test)_|rk_(?:live|test)_|whsec_|sk-ant-(?:api\d+-)?|sk-(?:proj-|svcacct-|admin-)?|"
                         r"nvapi-|AKIA|ASIA|gh[pousr]_|github_pat_|glpat-|AIza|xox[abposr]-|hf_|SG\.|SK|npm_|eyJ|"
                         r"https://hooks\.slack\.com/services/)")

    def masked(self, code: str) -> str:
        """How a hidden value appears in answers by default."""
        s = self.found[code]
        kind = s["kind"]
        if kind == "CARD":
            return f"••••{s['ending']}"
        if kind == "PRIVATE_KEY":
            return "[private key hidden]"
        if kind in ("PASSWORD", "SECRET", "TOKEN"):
            return "••••••••"
        m = self._PREFIX.match(s["value"])
        return f"{m.group(0) if m else ''}••••{s['ending']}"

    # "[KIND_code ...]" as written, or the bare "KIND_code" if the model dropped the brackets.
    _ANY = re.compile(r"\[[A-Z][A-Z_]*?_([0-9a-f]{6})\b[^\]\n]{0,60}\]|\b[A-Z][A-Z_]*?_([0-9a-f]{6})\b")

    def restore(self, answer: str, show: str = "masked", html_escape: bool = False) -> str:
        """Placeholders in the AI's answer back to masked text (default) or the real values.
        html_escape: the answer is shown as HTML, so real values are escaped."""
        if not self.found or not answer:
            return answer

        def sub(m):
            code = m.group(1) or m.group(2)
            if code not in self.found:
                return m.group(0)
            text = self.found[code]["value"] if show == "full" else self.masked(code)
            return html.escape(text, quote=False) if html_escape else text

        return self._ANY.sub(sub, answer)


def redact(text: str) -> str:
    """Hide secrets without keeping them (used for embeddings)."""
    return Redactor().redact(text)


def count(text: str) -> int:
    """How many different secrets are in text."""
    return len({hit[4] for hit in find(text)})
