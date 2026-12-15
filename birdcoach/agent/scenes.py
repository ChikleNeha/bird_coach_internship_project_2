"""Scene scripts, lenient reply evaluation and the code-owned 4-level hint ladder (English).

Evaluation philosophy: accept anything that *does the job* (any drink, "by credit card", typos, "No, thank you"),
and when it does not, say precisely what is missing. Hints always carry an idea: what the question wants, what the
learner said, what is off, a fill-in-the-blank frame, then the rule with examples that are NOT the answer.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from birdcoach.agent.guards import norm
from birdcoach.agent.schemas import Feedback, TargetWord


@dataclass(frozen=True)
class Hint:
    say: str  # tutor bubble (A1-level English, critic-checked). {said} = the learner's own words
    why: str  # explanation panel under the answer (simple English, not critic-limited)


@dataclass(frozen=True)
class Beat:
    id: str
    line: str  # scripted tutor line (A1-safe)
    uses: tuple[str, ...]  # lemmas present in `line`
    goal: str | None = None  # shown to the learner: what to do now
    tests: str | None = None  # lemma whose memory is exercised by the learner's reply
    skill: str | None = None
    answer: str = ""  # model answer (revealed only at hint level 4)
    explain: str = ""  # why the model answer is right (shown at level 4)
    hints: dict[str, tuple[Hint, Hint, Hint]] = field(default_factory=dict)  # error_type -> (L1, L2, L3)
    rule_note_skill: str | None = None


PATTERN_ORDER = Hint("Use this pattern: I want + a drink. Add please.",
                     "Pattern: I want + a/an + drink + please. For drinks you cannot count, skip a/an: I want water, please.")
PATTERN_PAY = Hint("We use “by” for ways to go or pay, like “by car”. We use “with” for things in your hand.",
                   "Rule: use by + a way of doing something (by car, by bus, by email). Use with + a thing you hold or use (with a pen, with cash).")

CAFE_LONDON: list[Beat] = [
    Beat("order", "Hi! Welcome to Sun Cafe. What do you want to drink?", ("want", "drink"), "Order a drink.", "want", "vocab_verbs_core",
         answer="I want a coffee, please.", explain="Name a drink, then say please. Any drink is fine: tea, juice, water, a latte...",
         rule_note_skill="vocab_food_cafe",
         hints={
             "incomplete": (Hint("You started well! What do you want? Say a drink after “I want”.", "You said the start of the sentence. Now add a drink. Example: I want ___, please. (tea, juice, water, coffee...)"),
                            Hint("You said “{said}”. Which drink do you want?", "Your answer does not have a drink word yet. Any drink works: coffee, tea, water, juice, milk, a soda..."), PATTERN_ORDER),
             "form": (Hint("The waiter asks about a drink. What drink do you want?", "Answer the waiter's question with a drink. Example: I want ___, please. You can say tea, juice, water or any drink you like."),
                      Hint("You said “{said}”. I do not see a drink in your answer.", "Put a drink word in your answer (coffee, tea, juice, water, ...)."), PATTERN_ORDER),
             "language": (Hint("Please answer in English. What drink do you want?", "Try English words. Example: I want ___, please. (tea, juice, water, coffee...)"),
                          Hint("You said “{said}”. Try to say it in English.", "Use simple English words. Write your answer like this: I want + a drink (tea, juice, water...), please."), PATTERN_ORDER),
         }),
    Beat("bill", "Here you are. Anything else, or do you want the bill?", ("bill", "want"), "Ask for the bill, or say you want nothing else.", "bill", "vocab_food_cafe",
         answer="The bill, please.", explain="Ask politely: The bill, please. You can also say: No, thank you, that is all.", rule_note_skill="articles",
         hints={
             "form": (Hint("I asked two things: anything else, or the bill? Choose one.", "Answer the question. You can ask for the bill (Example: ___, please) or say you want nothing else (Example: No, thank you)."),
                      Hint("You said “{said}”. Do you want the bill now?", "Tell the waiter what you want: you can ask for the bill, or say you want nothing else, for example: No, thank you."),
                      Hint("We call the paper with the price the “bill”. How do you ask for it, politely?", "Pattern: the + thing + please. The paper with the price is the bill (in the US also: the check).")),
             "language": (Hint("Please answer in English. Do you want anything else, or the bill?", "Answer in English. You can ask for the bill (Example: ___, please) or say you want nothing else (Example: No, thank you)."),
                          Hint("You said “{said}”. Try to say it in English.", "Use simple English words. Ask for the bill, or say no, thank you."),
                          Hint("We call the paper with the price the “bill”. How do you ask for it, politely?", "Pattern: the + thing + please. The paper with the price is the bill (in the US also: the check).")),
         }),
    Beat("pay", "Here is the bill. It is three dollars. How do you pay?", ("bill", "dollar", "pay"), "Say how you pay.", "by", "prepositions",
         answer="I pay by card.", explain="Use “by” for the way you pay: by card. You can also say: I pay with cash.", rule_note_skill="prepositions",
         hints={
             "preposition": (Hint("Good idea! But look at the small word before your way to pay.", "You named a way to pay. Good! But the small word before it is not right. In English the small word depends on the idea."),
                             Hint("You said “{said}”. We do not say that in English. Think of other ways: by car.", "Some small words go with some nouns. We say “by car”, not “in car” or “on car”. The same idea works for paying."),
                             PATTERN_PAY),
             "no_method": (Hint("How do you pay? Say the way: card or cash?", "Say HOW you pay. Ways to pay: card, cash, phone. Example: I pay ___ cash / ___ card (choose the small word)."),
                           Hint("You said “{said}”. I do not hear the way you pay.", "You said you pay, but not how. Add the way you pay to your answer: card or cash (or phone)."), PATTERN_PAY),
             "form": (Hint("I asked: how do you pay? Think about card or cash.", "The waiter wants to know how you pay. Ways to pay: card, cash, phone."),
                      Hint("You said “{said}”. That is not a way to pay.", "Name a way to pay: card, cash or phone. Example: I pay ___ ..."), PATTERN_PAY),
             "language": (Hint("Please answer in English. How do you pay?", "Answer in English. The waiter wants to know how you pay. Ways to pay: card, cash, phone."),
                          Hint("You said “{said}”. Try to say it in English.", "Use simple English words. Write your answer like this: I pay ___ card or I pay ___ cash (choose the small word)."), PATTERN_PAY),
         }),
    Beat("close", "Thank you for your visit. Goodbye!", ("thank",), None, None),
]
SCENES: dict[str, list[Beat]] = {"cafe_london": CAFE_LONDON}
PRAISE = {"minor_slip": "Good! Say please too. ", "ok": "Good! "}


def _article(lemma: str) -> str:
    return "an" if lemma[0] in "aeiou" else "a"


def spotlight(t: TargetWord) -> str:
    if t.pos == "n" and t.gender in ("ct", "unc"):  # countability is only known for the curated seed words
        return f"Do you want {t.lemma}?" if t.gender == "unc" else f"Do you want {_article(t.lemma)} {t.lemma}?"
    if t.pos == "adj":
        return f"Is it {t.lemma}?"
    return f'Use the word "{t.lemma}".'


def plan_scene(targets: list[TargetWord], scene_id: str = "cafe_london") -> list[str]:
    """Tutor line per beat; targets the scene does not already use are spotlighted (round-robin over the first
    three beats) so every target appears within the first 3 tutor turns."""
    beats = SCENES[scene_id]
    covered = {u for b in beats[:3] for u in b.uses}
    lines = [b.line for b in beats]
    for i, t in enumerate([t for t in targets if t.lemma not in covered][:5]):
        lines[i % 3] = lines[i % 3] + " " + spotlight(t)
    return lines


# ───────────────────────────── lenient evaluation ─────────────────────────────
ITEMS = set("""coffee tea water juice beer wine milk cake sandwich latte cappuccino espresso mocha soda cola lemonade chocolate smoothie
 cookie cookies biscuit biscuits croissant toast bread salad soup pasta pizza burger fries chips rice egg eggs fruit apple orange
 cheese chicken fish meat sugar breakfast lunch dinner snack muffin donut sparkling coke pepsi cocktail whisky vodka""".split())
STOP = set("""please plz pls a an the some one two three thanks thank you to drink have eat my for me and also hi hello yes ok okay can could may
 would like want i d ll will need give cup glass of bottle pot with no not do""".split())
FRAME = re.compile(r"\b(i want|i d like|i would like|i like|can i have|could i have|may i have|i have|give me|i need|i ll have|i will have|i ll take|i will take|i take|get me|bring me)\b")
METHOD = r"(card|cash|phone|money|coins|paypal|contactless|visa|mastercard|cheque|check)"
ADJ = r"((a|an|my|the|some|your|credit|debit|bank|mobile|bus|travel)\s+)*"
PAY_OK = re.compile(rf"\b(by|with|using)\s+{ADJ}{METHOD}\b")
PAY_BAD = re.compile(rf"\b(in|on|at|to|for|from|of|into)\s+{ADJ}{METHOD}\b")
BILL_OK = re.compile(r"\b(bill|check|receipt|pay|paying|total|how much)\b|\b(nothing|that s all|that is all|no thanks|no thank you|i m done|im done|all good|i m fine|that s it)\b")


def _fix_typos(plain: str, vocab: set[str], is_known: Callable[[str], bool]) -> str:
    out = []
    for tok in plain.split():
        if len(tok) >= 3 and tok not in vocab and not is_known(tok):
            m = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.74)
            tok = m[0] if m else tok
        out.append(tok)
    return " ".join(out)


def _wrong_language(text: str, is_known: Callable[[str], bool]) -> bool:
    toks = re.findall(r"[a-z']+", text.lower())
    if len(re.findall(r"[^\x00-\x7f]", text)) > 0:
        return True
    return len(toks) >= 2 and sum(is_known(t) or t in ITEMS or t in STOP for t in toks) / len(toks) < 0.5


def _judge_order(plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    plain = _fix_typos(plain, ITEMS, is_known)
    toks = plain.split()
    item = any(t in ITEMS for t in toks)
    frame = FRAME.search(plain)
    extra = [t for t in toks if t not in STOP and not (frame and t in frame.group(0).split())]
    off_topic = re.search(r"\b(want|like|need) to (?!drink|eat|have|order|try)", plain) and not item  # "I want to go home"
    if item or (frame and 0 < len(extra) <= 4 and not off_topic):
        polite = "please" in toks or "plz" in toks or "pls" in toks
        return Feedback(is_correct=True, minor_slip=not polite, tip=None if polite else "Tip: add “please” to be polite.")
    if frame:
        return Feedback(is_correct=False, error_type="incomplete")
    return Feedback(is_correct=False, error_type="language" if _wrong_language(text, is_known) else "form")


def _judge_bill(plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if BILL_OK.search(_fix_typos(plain, {"bill", "check", "receipt", "nothing"}, is_known)):
        return Feedback(is_correct=True)
    return Feedback(is_correct=False, error_type="language" if _wrong_language(text, is_known) else "form")


def _judge_pay(plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    plain = _fix_typos(plain, {"card", "cash", "phone", "money", "coins"}, is_known)
    if PAY_OK.search(plain):
        return Feedback(is_correct=True)
    if PAY_BAD.search(plain):
        return Feedback(is_correct=False, error_type="preposition")
    toks = plain.split()
    if _wrong_language(text, is_known):
        return Feedback(is_correct=False, error_type="language")
    if any(re.fullmatch(METHOD, t) for t in toks):  # "card", "cash please", "I pay card": understandable -> accept + tip
        return Feedback(is_correct=True, minor_slip=True, tip="Tip: a full answer is “I pay by card” or “I pay with cash”.")
    if "pay" in toks or "paying" in toks:
        return Feedback(is_correct=False, error_type="no_method")
    return Feedback(is_correct=False, error_type="language" if _wrong_language(text, is_known) else "form")


JUDGES = {"order": _judge_order, "bill": _judge_bill, "pay": _judge_pay}


def evaluate_reply(beat: Beat, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if beat.tests is None:
        return Feedback(is_correct=True)
    return JUDGES[beat.id](norm(text), text, is_known)


class HintLadder:
    """Hint level is owned by code, not the LLM: 1 idea -> 2 what is off in YOUR answer -> 3 rule + examples ->
    4 model answer (only after 4 failures or an explicit 'show me')."""

    @staticmethod
    def level(failed_attempts: int, wants_answer: bool, error_streak: int = 0) -> int:
        if wants_answer or failed_attempts >= 4:
            return 4
        return max(1, failed_attempts)

    @staticmethod
    def correct_forms(beat: Beat) -> list[str]:
        return [beat.answer] if beat.answer else []

    @staticmethod
    def pick(beat: Beat, error_type: str, level: int) -> Hint:
        table = beat.hints.get(error_type) or beat.hints.get("form") or next(iter(beat.hints.values()))
        return table[min(level, 3) - 1]
