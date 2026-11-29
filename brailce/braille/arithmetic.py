"""
Brailce Safe Arithmetic Engine
===============================

Deterministic arithmetic solver and pedagogical explanation generator
specifically designed for the Grade 1 DepEd curriculum (Method 1).

Pedagogical Principles (Grade 1 DepEd Mathematics):
    - Concrete, auditory step-by-step counting methods for blind learners.
    - Addition: "Counting on" (e.g. 5 + 3 -> start at 5, count up 6, 7, 8).
    - Subtraction: "Counting back" (e.g. 9 - 4 -> start at 9, count back 8, 7, 6, 5).
    - Zero Property: Adding or taking away 0 leaves the quantity unchanged.
    - Whole Numbers: Enforces whole-number constraints (no negative results in Grade 1).
    - Repeated Addition: Multiplications are explained as repeated groups.
    - Equal Sharing: Division explained as sharing equally among groups.
    - Deterministic & Safe: Absolutely no eval() or exec().
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Tuple, List, Union

from brailce.i18n.strings import get_string

logger = logging.getLogger(__name__)

_FIL_OPERATOR_WORDS = {"+": "dagdagan ng", "-": "bawasan ng", "*": "ulit ng", "/": "hatiin sa"}


def _fil_expression(tokens: List[str]) -> str:
    """Read a token list as a Filipino phrase: ['2','+','3'] -> '2 dagdagan ng 3'."""
    return " ".join(_FIL_OPERATOR_WORDS.get(t, t) for t in tokens)


@dataclass(frozen=True)
class MathSolution:
    """
    Structured outcome of an arithmetic calculation and pedagogical explanation.

    Attributes:
        expression:    Original cleaned math expression (e.g. "5 + 3").
        result:        Numeric result, or None if invalid/unsupported.
        result_str:    Display/speech representation of the result (e.g. "8").
        explanation:   Spoken step-by-step counting explanation for TTS.
        short_step:    Concise visual summary for compact display (e.g. "5 -> 6, 7, 8").
        is_valid:      Whether the expression was valid and solved.
        error_message: Optional friendly error explanation for the learner.
    """
    expression: str
    result: Optional[Union[int, float]]
    result_str: str
    explanation: str
    short_step: str
    is_valid: bool
    error_message: Optional[str] = None


class SafeArithmetic:
    """
    Deterministic solver for Grade 1 DepEd arithmetic problems.
    Generates step-by-step counting explanations without LLM dependencies.
    """

    @classmethod
    def solve(cls, raw_expr: str, language: str = "en") -> MathSolution:
        """
        Parse and evaluate a math expression, generating a Grade 1 explanation.

        Args:
            raw_expr: A string such as "5 + 3", "9 - 4", "5+3=", or "12 + 5".
            language: "en" for English, "fil" for Filipino (Tagalog).

        Returns:
            MathSolution dataclass.
        """
        lang = language.lower() if language else "en"
        cleaned = raw_expr.strip()
        # Remove trailing equals if typed
        if cleaned.endswith("="):
            cleaned = cleaned[:-1].strip()

        # Replace visual math symbols
        cleaned = cleaned.replace("×", "*").replace("÷", "/")

        if not cleaned:
            empty_exp = get_string("MATH_EMPTY_BUFFER", lang)
            return MathSolution(
                expression="",
                result=None,
                result_str="",
                explanation=empty_exp,
                short_step=get_string("BUFFER_EMPTY", lang),
                is_valid=False,
                error_message=empty_exp
            )

        # Check for invalid characters (letters, illegal symbols)
        invalid_chars = [ch for ch in cleaned if ch not in "0123456789+-*/. "]
        if invalid_chars:
            inv_exp = get_string("MATH_ERR_INVALID_CHARS", lang)
            return MathSolution(
                expression=cleaned,
                result=None,
                result_str="",
                explanation=inv_exp,
                short_step="Hindi wasto" if lang == "fil" else "Invalid characters",
                is_valid=False,
                error_message=inv_exp if lang == "fil" else f"Unsupported symbols: {', '.join(set(invalid_chars))}"
            )

        # Tokenize numbers and operators
        tokens = re.findall(r'(\d+(?:\.\d+)?|[+\-*/])', cleaned)
        if not tokens:
            no_tokens_exp = get_string("MATH_ERR_NO_TOKENS", lang)
            return MathSolution(
                expression=cleaned,
                result=None,
                result_str="",
                explanation=no_tokens_exp,
                short_step="Hindi wasto" if lang == "fil" else "Invalid input",
                is_valid=False,
                error_message=no_tokens_exp if lang == "fil" else "No valid math tokens found."
            )

        # Case 1: Single number entered (e.g. "5")
        if len(tokens) == 1:
            try:
                val = float(tokens[0])
                num = int(val) if val.is_integer() else val
                num_str = str(num)
                single_exp = f"Ang {num_str} ay {num_str}." if lang == "fil" else f"{num_str} equals {num_str}."
                return MathSolution(
                    expression=cleaned,
                    result=num,
                    result_str=num_str,
                    explanation=single_exp,
                    short_step=f"= {num_str}",
                    is_valid=True
                )
            except ValueError:
                pass

        # Check if first token is operator
        if tokens[0] in "+-*/":
            lead_exp = get_string("MATH_ERR_LEADING_OP", lang)
            return MathSolution(
                expression=cleaned,
                result=None,
                result_str="",
                explanation=lead_exp,
                short_step="Simula operator" if lang == "fil" else "Leading operator",
                is_valid=False,
                error_message=lead_exp if lang == "fil" else "Expression cannot start with an operator."
            )

        # Validate token pattern: should alternate number, op, number, op, number...
        if len(tokens) % 2 == 0:
            last_token = tokens[-1]
            if last_token in "+-*/":
                inc_exp = get_string("MATH_ERR_INCOMPLETE", lang)
                return MathSolution(
                    expression=cleaned,
                    result=None,
                    result_str="",
                    explanation=inc_exp,
                    short_step="Kulang" if lang == "fil" else "Incomplete",
                    is_valid=False,
                    error_message=inc_exp if lang == "fil" else f"Missing number after {last_token}"
                )
            mal_exp = get_string("MATH_ERR_MALFORMED", lang)
            return MathSolution(
                expression=cleaned,
                result=None,
                result_str="",
                explanation=mal_exp,
                short_step="Hindi wasto" if lang == "fil" else "Malformed",
                is_valid=False,
                error_message=mal_exp if lang == "fil" else "Malformed expression."
            )

        # If exactly 3 tokens: Binary operation (most common Grade 1 scenario)
        if len(tokens) == 3:
            return cls._solve_binary(tokens[0], tokens[1], tokens[2], cleaned, language=lang)

        # If more than 3 tokens: Chained operations (e.g. 2 + 3 + 4)
        return cls._solve_chained(tokens, cleaned, language=lang)

    @classmethod
    def _solve_binary(cls, token_a: str, op: str, token_b: str, original_expr: str, language: str = "en") -> MathSolution:
        """Evaluate a binary expression: A op B."""
        lang = language.lower() if language else "en"
        try:
            val_a = float(token_a)
            val_b = float(token_b)
        except ValueError:
            return MathSolution(
                expression=original_expr,
                result=None,
                result_str="",
                explanation="Hindi mabasa ang mga numero sa problema." if lang == "fil" else "Could not read the numbers in your problem.",
                short_step="Mali" if lang == "fil" else "Error",
                is_valid=False,
                error_message="Invalid numeric tokens."
            )

        is_int = val_a.is_integer() and val_b.is_integer()
        a = int(val_a) if is_int else val_a
        b = int(val_b) if is_int else val_b

        canonical_expr = f"{a} {op} {b}"

        if op == "+":
            ans = a + b
            ans_str = str(ans)
            explanation, short_step = cls._explain_addition(a, b, ans, language=lang)
            return MathSolution(
                expression=canonical_expr,
                result=ans,
                result_str=ans_str,
                explanation=explanation,
                short_step=short_step,
                is_valid=True
            )

        elif op == "-":
            # Grade 1 DepEd check: whole numbers only, no negative answers
            if a < b:
                neg_exp = get_string("MATH_ERR_NEGATIVE", lang, a=a, b=b)
                return MathSolution(
                    expression=canonical_expr,
                    result=None,
                    result_str="",
                    explanation=neg_exp,
                    short_step=f"{a} < {b} (Kulang)" if lang == "fil" else f"{a} < {b} (Not enough)",
                    is_valid=False,
                    error_message=neg_exp if lang == "fil" else f"Cannot subtract {b} from {a} in Grade 1."
                )

            ans = a - b
            ans_str = str(ans)
            explanation, short_step = cls._explain_subtraction(a, b, ans, language=lang)
            return MathSolution(
                expression=canonical_expr,
                result=ans,
                result_str=ans_str,
                explanation=explanation,
                short_step=short_step,
                is_valid=True
            )

        elif op == "*":
            ans = a * b
            ans_str = str(ans)
            explanation, short_step = cls._explain_multiplication(a, b, ans, language=lang)
            return MathSolution(
                expression=canonical_expr,
                result=ans,
                result_str=ans_str,
                explanation=explanation,
                short_step=short_step,
                is_valid=True
            )

        elif op == "/":
            if b == 0:
                div_zero_exp = get_string("MATH_ERR_DIVIDE_ZERO", lang)
                return MathSolution(
                    expression=canonical_expr,
                    result=None,
                    result_str="",
                    explanation=div_zero_exp,
                    short_step="Hinati sa sero" if lang == "fil" else "Divide by zero",
                    is_valid=False,
                    error_message=div_zero_exp if lang == "fil" else "Division by zero."
                )

            if isinstance(a, int) and isinstance(b, int) and a % b == 0:
                ans = a // b
                ans_str = str(ans)
                if lang == "fil":
                    explanation = (
                        f"Ang {a} hatiin sa {b} ay {ans_str}. "
                        f"Kung hahatiin natin nang pantay ang {a} sa {b} pangkat, "
                        f"may {ans_str} sa bawat pangkat. "
                        f"Kaya ang sagot ay {ans_str}."
                    )
                    short_step = f"Ibahagi {a} sa {b} pangkat = {ans_str}"
                else:
                    explanation = (
                        f"{a} divided by {b} equals {ans_str}. "
                        f"If you share {a} items equally into {b} groups, each group gets {ans_str}."
                    )
                    short_step = f"Share {a} in {b} groups = {ans_str}"
                return MathSolution(
                    expression=canonical_expr,
                    result=ans,
                    result_str=ans_str,
                    explanation=explanation,
                    short_step=short_step,
                    is_valid=True
                )
            elif isinstance(a, int) and isinstance(b, int):
                quot = a // b
                rem = a % b
                ans = quot
                ans_str = f"{quot} R{rem}"
                if lang == "fil":
                    explanation = (
                        f"Ang {a} hatiin sa {b} ay {quot}, at may natirang {rem}. "
                        f"Kung hahatiin natin nang pantay ang {a} sa {b} pangkat, "
                        f"may {quot} sa bawat pangkat, at may {rem} na natira. "
                        f"Kaya ang sagot ay {quot}, at may natirang {rem}."
                    )
                    short_step = f"{quot} R{rem}"
                else:
                    explanation = (
                        f"{a} divided by {b} equals {quot} with a remainder of {rem}. "
                        f"Each group gets {quot}, and there are {rem} left over."
                    )
                    short_step = f"{quot} R{rem}"
                return MathSolution(
                    expression=canonical_expr,
                    result=ans,
                    result_str=ans_str,
                    explanation=explanation,
                    short_step=short_step,
                    is_valid=True
                )
            else:
                ans = round(a / b, 2)
                ans_str = str(ans)
                explanation = f"Ang {a} hatiin sa {b} ay {ans_str}. Kaya ang sagot ay {ans_str}." if lang == "fil" else f"{a} divided by {b} equals {ans_str}."
                short_step = f"= {ans_str}"
                return MathSolution(
                    expression=canonical_expr,
                    result=ans,
                    result_str=ans_str,
                    explanation=explanation,
                    short_step=short_step,
                    is_valid=True
                )

        return MathSolution(
            expression=original_expr,
            result=None,
            result_str="",
            explanation=get_string("MATH_ERR_UNSUPPORTED_OP", lang),
            short_step="Unknown op",
            is_valid=False,
            error_message=f"Operator '{op}' is not supported."
        )

    # ---- Pedagogical Explanation Generators ----

    @classmethod
    def _explain_addition(cls, a: Union[int, float], b: Union[int, float], ans: Union[int, float], language: str = "en") -> Tuple[str, str]:
        """
        Generate Grade 1 'counting on' explanation for addition.
        """
        lang = language.lower() if language else "en"
        if not (isinstance(a, int) and isinstance(b, int) and isinstance(ans, int)):
            if lang == "fil":
                return (f"Ang {a} dagdagan ng {b} ay {ans}. Kaya ang sagot ay {ans}.", f"= {ans}")
            return (f"{a} plus {b} equals {ans}.", f"= {ans}")

        # Zero property
        if a == 0 and b == 0:
            if lang == "fil":
                return ("Ang 0 dagdagan ng 0 ay 0. Kaya ang sagot ay 0.", "= 0")
            return ("0 plus 0 equals 0. Zero plus zero is still zero!", "= 0")
        if b == 0:
            if lang == "fil":
                return (f"Ang {a} dagdagan ng 0 ay {ans}. Kapag nagdagdag tayo ng sero, hindi nagbabago ang {a}. Kaya ang sagot ay {ans}.", f"{a} + 0 = {ans}")
            return (f"{a} plus 0 equals {ans}. Adding zero leaves {a} unchanged! The answer is {ans}.", f"{a} + 0 = {ans}")
        if a == 0:
            if lang == "fil":
                return (f"Ang 0 dagdagan ng {b} ay {ans}. Magsimula tayo sa sero, at magdagdag ng {b}. Kaya ang sagot ay {ans}.", f"0 + {b} = {ans}")
            return (f"0 plus {b} equals {ans}. Starting at zero and adding {b} gives {ans}.", f"0 + {b} = {ans}")

        # Adding 1
        if b == 1:
            if lang == "fil":
                return (f"Ang {a} dagdagan ng 1 ay {ans}. Magsimula tayo sa {a}, at magbilang pa ng 1: {ans}. Kaya ang sagot ay {ans}.", f"{a} -> {ans}")
            return (f"{a} plus 1 equals {ans}. Count up 1 more from {a}: {ans}. The answer is {ans}.", f"{a} -> {ans}")

        # Adding small quantities (1 to 10) -> Pure Counting On
        if 1 < b <= 10:
            steps = list(range(a + 1, a + b + 1))
            steps_str = ", ".join(str(s) for s in steps)
            if lang == "fil":
                return (
                    f"Ang {a} dagdagan ng {b} ay {ans}. "
                    f"Magsimula tayo sa {a}, at magbilang pa ng {b}: {steps_str}. Kaya ang sagot ay {ans}.",
                    f"Simula {a} -> {steps_str}"
                )
            return (
                f"{a} plus {b} equals {ans}. Let's count together! "
                f"Start at {a}, and count up {b} more: {steps_str}. The answer is {ans}.",
                f"Start {a} -> {steps_str}"
            )

        # Adding larger 2-digit numbers -> Place Value (Tens and Ones)
        if a < 100 and b < 100:
            a_tens, a_ones = divmod(a, 10)
            b_tens, b_ones = divmod(b, 10)
            ones_sum = a_ones + b_ones
            tens_sum = a_tens + b_tens

            if ones_sum < 10:
                tens_val = tens_sum * 10
                if lang == "fil":
                    return (
                        f"Ang {a} dagdagan ng {b} ay {ans}. "
                        f"Pagsamahin muna natin ang mga isahan: ang {a_ones} at {b_ones} ay {ones_sum}. "
                        f"Pagkatapos, ang mga sampuan: ang {a_tens} sampuan at {b_tens} sampuan ay {tens_sum} sampuan, o {tens_val}. "
                        f"Ang {tens_val} at {ones_sum} ay {ans}. Kaya ang sagot ay {ans}.",
                        f"{a} + {b} = {ans}"
                    )
                return (
                    f"{a} plus {b} equals {ans}. Let's solve by place value! "
                    f"First add the ones: {a_ones} plus {b_ones} is {ones_sum}. "
                    f"Then add the tens: {a_tens} tens plus {b_tens} tens is {tens_sum} tens, or {tens_val}. "
                    f"{tens_val} plus {ones_sum} is {ans}.",
                    f"Ones: {ones_sum}, Tens: {tens_sum}0 -> {ans}"
                )
            else:
                intermediate = a + (b_tens * 10)
                if lang == "fil":
                    return (
                        f"Ang {a} dagdagan ng {b} ay {ans}. Magsimula tayo sa {a}. "
                        f"Idagdag muna natin ang {b_tens * 10}, kaya magiging {intermediate}. "
                        f"Pagkatapos, idagdag ang {b_ones}, kaya magiging {ans}. Kaya ang sagot ay {ans}.",
                        f"{a} + {b_tens*10} = {intermediate} -> {ans}"
                    )
                return (
                    f"{a} plus {b} equals {ans}. Start at {a}. "
                    f"Add {b_tens * 10} to get {intermediate}, then add {b_ones} more to get {ans}.",
                    f"{a} + {b_tens*10} = {intermediate} -> {ans}"
                )

        if lang == "fil":
            return (
                f"Ang {a} dagdagan ng {b} ay {ans}. Magsimula tayo sa {a}, at idagdag ang {b}. Kaya ang sagot ay {ans}.",
                f"{a} + {b} = {ans}"
            )
        return (
            f"{a} plus {b} equals {ans}. Start at {a} and add {b} to get {ans}.",
            f"{a} + {b} = {ans}"
        )

    @classmethod
    def _explain_subtraction(cls, a: Union[int, float], b: Union[int, float], ans: Union[int, float], language: str = "en") -> Tuple[str, str]:
        """
        Generate Grade 1 'counting back' explanation for subtraction.
        """
        lang = language.lower() if language else "en"
        if not (isinstance(a, int) and isinstance(b, int) and isinstance(ans, int)):
            if lang == "fil":
                return (f"Ang {a} bawasan ng {b} ay {ans}. Kaya ang sagot ay {ans}.", f"= {ans}")
            return (f"{a} minus {b} equals {ans}.", f"= {ans}")

        # Subtracting 0
        if b == 0:
            if lang == "fil":
                return (f"Ang {a} bawasan ng 0 ay {ans}. Kapag nagbawas tayo ng sero, hindi nagbabago ang {a}. Kaya ang sagot ay {ans}.", f"{a} - 0 = {ans}")
            return (f"{a} minus 0 equals {ans}. Taking away zero leaves {a} unchanged! The answer is {ans}.", f"{a} - 0 = {ans}")

        # Subtracting same number
        if a == b:
            if lang == "fil":
                return (f"Ang {a} bawasan ng {b} ay 0. Kapag binawas natin ang lahat, wala nang natira. Kaya ang sagot ay 0.", f"{a} - {b} = 0")
            return (f"{a} minus {b} equals 0. Taking away all {b} leaves zero! The answer is 0.", f"{a} - {b} = 0")

        # Subtracting 1
        if b == 1:
            if lang == "fil":
                return (f"Ang {a} bawasan ng 1 ay {ans}. Magsimula tayo sa {a}, at magbilang pabalik ng 1: {ans}. Kaya ang sagot ay {ans}.", f"{a} -> {ans}")
            return (f"{a} minus 1 equals {ans}. Count back 1 from {a}: {ans}. The answer is {ans}.", f"{a} -> {ans}")

        # Subtracting small quantities (1 to 10) -> Pure Counting Back
        if 1 < b <= 10:
            steps = list(range(a - 1, a - b - 1, -1))
            steps_str = ", ".join(str(s) for s in steps)
            if lang == "fil":
                return (
                    f"Ang {a} bawasan ng {b} ay {ans}. "
                    f"Magsimula tayo sa {a}, at magbilang pabalik ng {b}: {steps_str}. Kaya ang sagot ay {ans}.",
                    f"Simula {a} -> {steps_str}"
                )
            return (
                f"{a} minus {b} equals {ans}. Let's count back! "
                f"Start at {a}, and count back {b}: {steps_str}. The answer is {ans}.",
                f"Start {a} -> {steps_str}"
            )

        # Subtracting larger 2-digit numbers -> Place Value
        if a < 100 and b < 100:
            a_tens, a_ones = divmod(a, 10)
            b_tens, b_ones = divmod(b, 10)

            if a_ones >= b_ones:
                ones_diff = a_ones - b_ones
                tens_diff = a_tens - b_tens
                tens_word = "ten" if tens_diff == 1 else "tens"
                if lang == "fil":
                    return (
                        f"Ang {a} bawasan ng {b} ay {ans}. "
                        f"Ibawas muna natin ang mga isahan: ang {a_ones} bawasan ng {b_ones} ay {ones_diff}. "
                        f"Pagkatapos, ang mga sampuan: ang {a_tens} sampuan bawasan ng {b_tens} sampuan ay {tens_diff} sampuan. "
                        f"Kaya ang sagot ay {ans}.",
                        f"{a} - {b} = {ans}"
                    )
                return (
                    f"{a} minus {b} equals {ans}. First subtract the ones: "
                    f"{a_ones} minus {b_ones} is {ones_diff}. "
                    f"Then subtract the tens: {a_tens} tens minus {b_tens} tens is {tens_diff} {tens_word}. "
                    f"The answer is {ans}.",
                    f"Ones: {ones_diff}, Tens: {tens_diff}0 -> {ans}"
                )
            else:
                intermediate = a - (b_tens * 10)
                if lang == "fil":
                    return (
                        f"Ang {a} bawasan ng {b} ay {ans}. Magsimula tayo sa {a}. "
                        f"Ibawas muna natin ang {b_tens * 10}, kaya magiging {intermediate}. "
                        f"Pagkatapos, ibawas ang {b_ones}, kaya magiging {ans}. Kaya ang sagot ay {ans}.",
                        f"{a} - {b_tens*10} = {intermediate} -> {ans}"
                    )
                return (
                    f"{a} minus {b} equals {ans}. Start at {a}. "
                    f"Subtract {b_tens * 10} to get {intermediate}, then take away {b_ones} more to get {ans}.",
                    f"{a} - {b_tens*10} = {intermediate} -> {ans}"
                )

        if lang == "fil":
            return (
                f"Ang {a} bawasan ng {b} ay {ans}. Kaya ang sagot ay {ans}.",
                f"{a} - {b} = {ans}"
            )
        return (
            f"{a} minus {b} equals {ans}. Start at {a} and take away {b} to get {ans}.",
            f"{a} - {b} = {ans}"
        )

    @classmethod
    def _explain_multiplication(cls, a: Union[int, float], b: Union[int, float], ans: Union[int, float], language: str = "en") -> Tuple[str, str]:
        lang = language.lower() if language else "en"
        if not (isinstance(a, int) and isinstance(b, int) and isinstance(ans, int)):
            if lang == "fil":
                return (f"Ang {a} ulit ng {b} ay {ans}. Kaya ang sagot ay {ans}.", f"= {ans}")
            return (f"{a} times {b} equals {ans}.", f"= {ans}")

        if lang == "fil":
            if a == 0 or b == 0:
                return (f"Ang {a} ulit ng {b} ay 0. Kapag pinarami sa sero ang kahit anong bilang, sero ang sagot. Kaya ang sagot ay 0.", f"{a} * {b} = 0")
            if a == 1:
                return (f"Ang 1 ulit ng {b} ay {ans}. Ang isang pangkat ng {b} ay {ans} pa rin. Kaya ang sagot ay {ans}.", f"1 * {b} = {ans}")
            if a <= 5:
                groups_str = ", ".join([str(b)] * (a - 1)) + f", at {b}"
                return (
                    f"Ang {a} ulit ng {b} ay {ans}. Ibig sabihin, may {a} pangkat ng {b}. "
                    f"Kapag pinagsama natin ang {groups_str}, magiging {ans}. Kaya ang sagot ay {ans}.",
                    f"{a} pangkat ng {b} = {ans}"
                )
            return (f"Ang {a} ulit ng {b} ay {ans}. Ibig sabihin, may {a} pangkat ng {b}. Kaya ang sagot ay {ans}.", f"{a} pangkat ng {b} = {ans}")

        # Zero property
        if a == 0 or b == 0:
            return (
                f"{a} times {b} equals 0. Any number multiplied by zero is zero.",
                f"{a} * {b} = 0"
            )

        # Identity property
        if b == 1:
            return (
                f"{a} times 1 equals {ans}. 1 group of {a} is {ans}.",
                f"{a} * 1 = {ans}"
            )

        if a == 1:
            return (
                f"1 times {b} equals {ans}. 1 group of {b} is {ans}.",
                f"1 * {b} = {ans}"
            )

        # Repeated addition concept
        if a <= 5:
            groups_str = " plus ".join([str(b)] * a)
            return (
                f"{a} times {b} equals {ans}. That is {a} groups of {b}: "
                f"{groups_str} equals {ans}.",
                f"{a} groups of {b} = {ans}"
            )

        return (
            f"{a} times {b} equals {ans}. That is {a} groups of {b}, which makes {ans}.",
            f"{a} groups of {b} = {ans}"
        )
    @classmethod
    def _solve_chained(cls, tokens: List[str], original_expr: str, language: str = "en") -> MathSolution:
        """
        Evaluate chained expressions with correct operator precedence (* and / before + and -).
        """
        lang = language.lower() if language else "en"
        try:
            # Check for division by zero upfront
            for idx in range(1, len(tokens), 2):
                if tokens[idx] == "/" and float(tokens[idx + 1]) == 0:
                    div_zero = get_string("MATH_ERR_DIVIDE_ZERO", lang)
                    return MathSolution(
                        expression=original_expr,
                        result=None,
                        result_str="",
                        explanation=div_zero,
                        short_step="Hinati sa sero" if lang == "fil" else "Divide by zero",
                        is_valid=False,
                        error_message=div_zero if lang == "fil" else "Division by zero."
                    )

            # Check if there are high-precedence operators (* or /) alongside low-precedence (+ or -)
            has_high = any(t in "*/" for t in tokens[1::2])
            has_low = any(t in "+-" for t in tokens[1::2])

            if has_high and has_low:
                # Precedence evaluation: Pass 1 (* and /), Pass 2 (+ and -)
                steps_desc = []
                cur_tokens = list(tokens)

                # Pass 1: Reduce all * and /
                idx = 1
                while idx < len(cur_tokens):
                    op = cur_tokens[idx]
                    if op in "*/":
                        a_val = float(cur_tokens[idx - 1])
                        b_val = float(cur_tokens[idx + 1])
                        a_str = str(int(a_val) if a_val.is_integer() else a_val)
                        b_str = str(int(b_val) if b_val.is_integer() else b_val)
                        if op == "*":
                            res = a_val * b_val
                            r_str = str(int(res) if res.is_integer() else round(res, 2))
                            steps_desc.append(f"ang {a_str} ulit ng {b_str} ay {r_str}" if lang == "fil" else f"multiply {a_str} and {b_str} to get {r_str}")
                        else:
                            res = a_val / b_val
                            r_str = str(int(res) if res.is_integer() else round(res, 2))
                            steps_desc.append(f"ang {a_str} hatiin sa {b_str} ay {r_str}" if lang == "fil" else f"divide {a_str} by {b_str} to get {r_str}")

                        cur_tokens[idx - 1:idx + 2] = [r_str]
                    else:
                        idx += 2

                # Pass 2: Reduce all + and -
                idx = 1
                while idx < len(cur_tokens):
                    op = cur_tokens[idx]
                    a_val = float(cur_tokens[idx - 1])
                    b_val = float(cur_tokens[idx + 1])
                    a_str = str(int(a_val) if a_val.is_integer() else a_val)
                    b_str = str(int(b_val) if b_val.is_integer() else b_val)
                    if op == "-":
                        if a_val < b_val:
                            neg_msg = get_string("MATH_ERR_NEGATIVE", lang, a=a_str, b=b_str)
                            return MathSolution(
                                expression=original_expr,
                                result=None,
                                result_str="",
                                explanation=neg_msg,
                                short_step="Kulang" if lang == "fil" else "Underflow",
                                is_valid=False,
                                error_message="Negative result encountered in chained subtraction."
                            )
                        res = a_val - b_val
                        r_str = str(int(res) if res.is_integer() else round(res, 2))
                        steps_desc.append(f"ang {a_str} bawasan ng {b_str} ay {r_str}" if lang == "fil" else f"subtract {b_str} from {a_str} to get {r_str}")
                    else:
                        res = a_val + b_val
                        r_str = str(int(res) if res.is_integer() else round(res, 2))
                        steps_desc.append(f"ang {a_str} dagdagan ng {b_str} ay {r_str}" if lang == "fil" else f"add {a_str} and {b_str} to get {r_str}")

                    cur_tokens[idx - 1:idx + 2] = [r_str]

                final_val = float(cur_tokens[0])
                ans = int(final_val) if final_val.is_integer() else round(final_val, 2)
                ans_str = str(ans)

                if lang == "fil":
                    joined_steps = ". Pagkatapos, ".join(steps_desc)
                    explanation = (
                        f"Ang {_fil_expression(tokens)} ay {ans_str}. "
                        f"Unahin natin ang pagpaparami at paghahati. Una, {joined_steps}. "
                        f"Kaya ang sagot ay {ans_str}."
                    )
                else:
                    if len(steps_desc) == 1:
                        explanation = f"{' '.join(tokens)} equals {ans_str}. {steps_desc[0].capitalize()}. The answer is {ans_str}."
                    else:
                        first_steps = ", then ".join(steps_desc)
                        explanation = f"{' '.join(tokens)} equals {ans_str}. First {first_steps}. The final answer is {ans_str}."

                short_step = f"= {ans_str}"
                return MathSolution(
                    expression=" ".join(tokens),
                    result=ans,
                    result_str=ans_str,
                    explanation=explanation,
                    short_step=short_step,
                    is_valid=True
                )

            else:
                # Left-to-right evaluation for same-precedence operators (e.g. 2 + 3 + 4)
                current_val = float(tokens[0])
                steps_desc = []

                i = 1
                while i < len(tokens):
                    op = tokens[i]
                    next_val = float(tokens[i + 1])
                    prev_val = current_val

                    if lang == "fil":
                        op_word = {"+": "dagdagan ng", "-": "bawasan ng", "*": "ulit ng", "/": "hatiin sa"}.get(op, op)
                    else:
                        op_word = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}.get(op, op)

                    if op == "+":
                        current_val += next_val
                    elif op == "-":
                        if prev_val < next_val:
                            a_disp = int(prev_val) if prev_val.is_integer() else prev_val
                            b_disp = int(next_val) if next_val.is_integer() else next_val
                            return MathSolution(
                                expression=original_expr,
                                result=None,
                                result_str="",
                                explanation=get_string("MATH_ERR_NEGATIVE", lang, a=a_disp, b=b_disp),
                                short_step="Kulang" if lang == "fil" else "Underflow",
                                is_valid=False,
                                error_message="Negative result encountered in chained subtraction."
                            )
                        current_val -= next_val
                    elif op == "*":
                        current_val *= next_val
                    elif op == "/":
                        current_val /= next_val
                    else:
                        return MathSolution(
                            expression=original_expr,
                            result=None,
                            result_str="",
                            explanation=get_string("MATH_ERR_UNSUPPORTED_OP", lang),
                            short_step="Error",
                            is_valid=False,
                            error_message=f"Operator '{op}' is unsupported."
                        )

                    p_str = str(int(prev_val) if prev_val.is_integer() else prev_val)
                    n_str = str(int(next_val) if next_val.is_integer() else next_val)
                    c_str = str(int(current_val) if current_val.is_integer() else current_val)
                    steps_desc.append(f"Ang {p_str} {op_word} {n_str} ay {c_str}" if lang == "fil" else f"{p_str} {op_word} {n_str} is {c_str}")
                    i += 2

                ans = int(current_val) if current_val.is_integer() else round(current_val, 2)
                ans_str = str(ans)
                if lang == "fil":
                    explanation = (
                        f"Ang {_fil_expression(tokens)} ay {ans_str}. "
                        + ". Pagkatapos, ".join(s[0].lower() + s[1:] if i else s for i, s in enumerate(steps_desc))
                        + f". Kaya ang sagot ay {ans_str}."
                    )
                else:
                    explanation = (
                        f"{' '.join(tokens)} equals {ans_str}. "
                        + ". ".join(steps_desc)
                        + f". The final answer is {ans_str}."
                    )
                short_step = " -> ".join([tokens[0]] + [str(int(current_val) if current_val.is_integer() else current_val)])

                return MathSolution(
                    expression=" ".join(tokens),
                    result=ans,
                    result_str=ans_str,
                    explanation=explanation,
                    short_step=short_step,
                    is_valid=True
                )

        except Exception as exc:
            logger.exception("Error evaluating chained expression: %s", exc)
            return MathSolution(
                expression=original_expr,
                result=None,
                result_str="",
                explanation=get_string("MATH_ERR_CALC", lang),
                short_step="Error",
                is_valid=False,
                error_message=str(exc)
            )
