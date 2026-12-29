"""Small formatting helpers of the user interface."""

import math
import re
from fractions import Fraction


def fmt_n(n):
    """Show an exponent as a small fraction when it is one (2/3), otherwise as a decimal."""
    f = Fraction(n).limit_denominator(24)
    if f.denominator > 1 and abs(float(f) - n) < 1e-9:
        return f"{f.numerator}/{f.denominator}"
    return f"{n:g}"


def parse_number(text):
    """A number typed in a field: 12.5, 1e-3, or a short sum / product such as -4*pi or 3/4."""
    text = str(text).strip().replace("−", "-").replace("π", "pi").replace("pi", repr(math.pi))
    if "**" in text or not re.fullmatch(r"[0-9eE+\-*/().\s]+", text):
        raise ValueError(f"not a number: {text!r}")
    try:
        return float(eval(text, {"__builtins__": {}}, {}))  # only digits and + - * / ( ) can get here
    except (SyntaxError, NameError, TypeError) as exc:
        raise ValueError(f"not a number: {text!r}") from exc
