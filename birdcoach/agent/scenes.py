"""Scene library, session planning, lenient reply evaluation and the code-owned 4-level hint ladder (English).

PRD: the planner "picks a setting that fits the words" and the fallback is "template scenes per skill with slots for
target words". So:
  * a SCENE LIBRARY (café, shop, trip, city, doctor, job interview ...), each scene covering the words its scripted lines
    literally contain;
  * `plan_session` picks the scene that covers the most target words (and is not above the learner's level);
  * target words no scene covers get a short WORD-PRACTICE beat ("say a sentence with it") instead of being forced into an
    unrelated scene; this is shown honestly in the UI as "Word practice".
Evaluation is lenient and goal-based; hints always carry an idea (see `Hint`).
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from birdcoach.agent.guards import norm
from birdcoach.agent.schemas import Feedback, TargetWord
from birdcoach.data.seeds import LEVELS, lexicon_seeds

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
FORM_TO_LEMMA: dict[str, str] = {f: s.lemma for s in lexicon_seeds() for f in s.forms}
CONTENT_POS = {"n", "adj", "vblex", "vbmod"}


@dataclass(frozen=True)
class Hint:
    say: str  # tutor bubble (level-appropriate English, critic-checked). {said} = the learner's own words
    why: str  # explanation panel under the answer (simple English, not critic-limited)


@dataclass(frozen=True)
class Beat:
    id: str
    line: str  # scripted tutor line (vetted at author time by a unit test)
    uses: tuple[str, ...] = ()
    goal: str | None = None  # shown to the learner: what to do now
    tests: str | None = None  # lemma whose memory is exercised by the learner's reply
    skill: str | None = None
    answer: str = ""  # model answer (revealed only at hint level 4)
    explain: str = ""
    hints: dict[str, tuple[Hint, Hint, Hint]] = field(default_factory=dict)
    judge: str = ""  # key in JUDGES (defaults to the beat id)
    params: dict = field(default_factory=dict)
    rule_note_skill: str | None = None


@dataclass(frozen=True)
class Scene:
    id: str
    title: str  # shown in the UI
    level: str  # lowest CEFR level that may get this scene
    beats: tuple[Beat, ...]  # last beat = closing line (tests=None)

    def lemmas(self) -> set[str]:
        """Words the learner actually meets in the scripted tutor lines of the first three turns."""
        toks = {t for b in self.beats[:3] for t in TOKEN.findall(b.line.lower())}
        return {FORM_TO_LEMMA[t] for t in toks if t in FORM_TO_LEMMA} | toks


def mk_hints(idea_say: str, idea_why: str, missing_say: str, missing_why: str, rule_say: str, rule_why: str) -> dict[str, tuple[Hint, Hint, Hint]]:
    rule = Hint(rule_say, rule_why)
    return {
        "form": (Hint(idea_say, idea_why), Hint("You said “{said}”. " + missing_say, missing_why), rule),
        "language": (Hint("Please answer in English. " + idea_say, idea_why), Hint("You said “{said}”. Try to say it in English.", "Use simple English words. " + idea_why), rule),
    }


# ───────────────────────────── scene: café (A1) ─────────────────────────────
PATTERN_ORDER = Hint("Use this pattern: I want + a drink. Add please.",
                     "Pattern: I want + a/an + drink + please. For drinks you cannot count, skip a/an: I want water, please.")
PATTERN_PAY = Hint("We use “by” for ways to go or pay, like “by car”. We use “with” for things in your hand.",
                   "Rule: use by + a way of doing something (by car, by bus, by email). Use with + a thing you hold or use (with a pen, with cash).")
CAFE = Scene("cafe_london", "Order a coffee at Sun Cafe", "A1", (
    Beat("order", "Hi! Welcome to Sun Cafe. What do you want to drink? Coffee, tea or water?", goal="Order a drink.", tests="want", skill="vocab_verbs_core",
         answer="I want a coffee, please.", explain="Name a drink, then say please. Any drink is fine: tea, juice, water, a latte...", rule_note_skill="vocab_food_cafe",
         hints={
             "incomplete": (Hint("You started well! What do you want? Say a drink after “I want”.", "You said the start of the sentence. Now add a drink. Example: I want ___, please. (tea, juice, water, coffee...)"),
                            Hint("You said “{said}”. Which drink do you want?", "Your answer does not have a drink word yet. Any drink works: coffee, tea, water, juice, milk, a soda..."), PATTERN_ORDER),
             "form": (Hint("The waiter asks about a drink. What drink do you want?", "Answer the waiter's question with a drink. Example: I want ___, please. You can say tea, juice, water or any drink you like."),
                      Hint("You said “{said}”. I do not see a drink in your answer.", "Put a drink word in your answer (coffee, tea, juice, water, ...)."), PATTERN_ORDER),
             "language": (Hint("Please answer in English. What drink do you want?", "Try English words. Example: I want ___, please. (tea, juice, water, coffee...)"),
                          Hint("You said “{said}”. Try to say it in English.", "Use simple English words: I want + a drink, please."), PATTERN_ORDER)}),
    Beat("bill", "Here you are. Anything else, or do you want the bill?", goal="Ask for the bill, or say you want nothing else.", tests="bill", skill="vocab_food_cafe",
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
                             Hint("You said “{said}”. We do not say that in English. Think of other ways: by car.", "Some small words go with some nouns. We say “by car”, not “in car” or “on car”. The same idea works for paying."), PATTERN_PAY),
             "no_method": (Hint("How do you pay? Say the way: card or cash?", "Say HOW you pay. Ways to pay: card, cash, phone. Example: I pay ___ cash / ___ card (choose the small word)."),
                           Hint("You said “{said}”. I do not hear the way you pay.", "You said you pay, but not how. Add the way you pay to your answer: card or cash (or phone)."), PATTERN_PAY),
             "form": (Hint("I asked: how do you pay? Think about card or cash.", "The waiter wants to know how you pay. Ways to pay: card, cash, phone."),
                      Hint("You said “{said}”. That is not a way to pay.", "Name a way to pay: card, cash or phone. Example: I pay ___ ..."), PATTERN_PAY),
             "language": (Hint("Please answer in English. How do you pay?", "Answer in English. The waiter wants to know how you pay. Ways to pay: card, cash, phone."),
                          Hint("You said “{said}”. Try to say it in English.", "Use simple English words. Write your answer like this: I pay ___ card or I pay ___ cash (choose the small word)."), PATTERN_PAY)}),
    Beat("close", "Thank you for your visit. Goodbye!"),
))

# ───────────────────────────── scene: shop (A1) ─────────────────────────────
SHOP = Scene("shop", "Buy food at the shop", "A1", (
    Beat("shop_want", "Hi! Welcome to the shop. What do you want to buy?", goal="Say what you want to buy.", tests="buy", skill="vocab_food_market", judge="open", params={"min": 1},
         answer="I want some bread, please.", explain="Say what you want to buy. Example: I want some bread, please. Any thing in the shop is fine.",
         hints=mk_hints("What do you want to buy? Name a thing.", "Answer with the thing you want to buy. Example: I want ___, please. (bread, apples, cheese, rice...)",
                        "I do not see a thing to buy.", "Your answer does not name anything to buy. Name one: bread, apples, cheese, rice, fish, eggs...",
                        "Use: I want + a thing. Add please.", "Pattern: I want + a thing + please. For things you cannot count, say some: I want some rice.")),
    Beat("shop_price", "I have apples, cheese and rice. Ask me: How much is it?", ("apple", "cheese", "rice"), "Ask about the price.", "cost", "vocab_food_market", "How much is the cheese?",
         "Start with How much, then is or are, then the thing: How much is the cheese? How much are the apples?", judge="question", params={"wh": ("how much", "how many")},
         hints=mk_hints("Ask me about the price. Start with “How much”.", "To ask the price, start with How much. Pattern: How much + is/are + the thing?",
                        "I do not hear a question about the price.", "Your answer is not a question about the price. Start with How much and use a thing from the shop.",
                        "Use: How much + is or are + a thing?", "Rule: use is with one thing (How much is the rice?) and are with many things (How much are the eggs?).")),
    Beat("shop_bag", "It is three dollars. Do you want a bag?", ("dollar", "bag"), "Say yes or no.", "bag", "vocab_food_market", "Yes, please.",
         "Answer yes or no. Say: Yes, please. or: No, thank you.", judge="yes_no",
         hints=mk_hints("I asked a yes or no question. Do you want a bag?", "Answer the question with yes or no. You can add please or thank you.",
                        "I do not hear yes or no.", "Start your answer with the word yes or the word no. Then you can add more words if you like.", "Use: yes or no, then please or thank you.", "Short answers are fine. Start with yes or no, then add please or thank you.")),
    Beat("close", "Here you are. Have a nice day. Goodbye!"),
))

# ───────────────────────────── scene: trip (A2) ─────────────────────────────
VEHICLES = set("train bus car plane airplane flight bike bicycle taxi boat ship walk walking foot subway metro tram".split())
TRIP = Scene("trip", "Plan a trip", "A2", (
    Beat("trip_where", "Let's start your trip! Where do you want to go?", ("trip", "start"), "Say where you want to go.", "go", "vocab_verbs_travel", "I want to go to London.",
         "Say a place. Example: I want to go to London. Any city or country is fine.", judge="open", params={"min": 1},
         hints=mk_hints("Where do you want to go? Name a city.", "Name a place you want to see. Example: I want to go to ___.", "I do not see a place.",
                        "Your answer does not name a place. Say a city or a country.", "Use: I want to go to + a place.", "Pattern: I want to go to + place. Use “to” before a place: to Paris, to the airport.")),
    Beat("trip_how", "Nice! How do you go? By train, by bus or by car?", ("train", "bus", "car"), "Say how you go.", "by", "prepositions", "I go by train.",
         "Use “by” for the way you go: by train, by bus, by car.", judge="keywords", params={"words": VEHICLES, "tip": "Tip: a full answer is “I go by train.”", "tip_unless": r"\b(by|on|take|go)\b"},
         hints=mk_hints("How do you go? Choose a way.", "Choose a way to go: train, bus, car, plane... Example: I go ___ train (choose the small word).", "I do not hear a way to go.",
                        "Add a way to go to your answer: train, bus, car, plane, bike or taxi.", "We use “by” for ways to go: by car.", "Rule: by + a way to go (by car, by bus). On foot is special: I go on foot.")),
    Beat("trip_days", "How many days is your trip?", ("trip", "day"), "Say how many days.", "day", "vocab_time", "Five days.",
         "Say a number and days: Five days. Or: My trip is five days.", judge="number", params={"tip": "Tip: add the word days, like “five days”.", "tip_unless": r"\b(day|days|week|weeks|month|months|night|nights)\b"},
         hints=mk_hints("Say a number. How many days is your trip?", "Answer with a number and the word days. Example: ___ days.", "I do not hear a number.",
                        "Add a number to your answer, with letters (one, two, three...) or digits (1, 2, 3).", "Use: number + days.",
                        "Pattern: number + day(s). One day, two days. After one we say day, after two or more we say days.")),
    Beat("close", "Have a nice trip! Goodbye!"),
))

# ───────────────────────────── scene: city (A2) ─────────────────────────────
CITY = Scene("city", "Help a visitor in the city", "A2", (
    Beat("city_bank", "Hello! I am new in this city. Where is the bank?", ("city", "bank"), "Tell me where the bank is.", "bank", "vocab_places", "It is near the station.",
         "Say where it is. You can make it up! Example: It is near the station.", judge="open", params={"min": 2},
         hints=mk_hints("Tell me where the bank is. Use a place word.", "Say where the bank is. You can make it up! Example: It is near ___.", "I do not hear where it is.",
                        "Say a place: near the shop, next to the hotel... A full sentence is best.", "Use: It is near + a place.", "Pattern: It is + near / next to + the place. Example: It is next to the hotel.")),
    Beat("city_bridge", "Thank you! Is there a bridge near the station?", ("bridge", "station"), "Say yes or no.", "bridge", "there_is_are", "Yes, there is.",
         "Answer yes or no. You can say more: Yes, there is. / No, there is not.", judge="yes_no",
         hints=mk_hints("I asked a yes or no question. Is there a bridge near the station?", "Answer with yes or no. You can say more, for example: ..., there is a bridge.",
                        "I do not hear yes or no.", "Start your answer with the word yes or the word no. Then you can add more words if you like.", "Use: yes or no, then more if you like.", "Short answers are fine. Start with yes or no, then add more if you like.")),
    Beat("city_hospital", "Good! How do I go to the hospital?", ("hospital",), "Say how to go there.", "hospital", "vocab_places", "Go by bus.",
         "Say a way: Go by bus. Or: Go straight, then left.", judge="keywords", params={"words": VEHICLES | {"straight", "left", "right"}},
         hints=mk_hints("How do I go there? Say a way.", "Tell me how to get there: by bus, by train, on foot, or with directions like straight, left, right.", "I do not hear a way to go.",
                        "Add a way: by bus, by train, walk, straight, left or right.", "Use: Go by + a way.", "Pattern: Go + by + a way (bus, train, car), or: Go straight / left / right.")),
    Beat("close", "Thank you very much! Goodbye!"),
))

# ───────────────────────────── scene: doctor (A2) ─────────────────────────────
DOCTOR = Scene("doctor", "Visit the doctor", "A2", (
    Beat("doc_how", "Hello! I am the doctor. How are you today?", ("doctor",), "Say how you are.", "doctor", "vocab_health", "I am good, thank you.",
         "Say how you are. Example: I am good, thank you.", judge="open", params={"min": 1},
         hints=mk_hints("How are you today? Tell the doctor.", "Say how you are today. Example: I am ___, thank you.", "I do not hear how you are.", "Say a word for how you are: good, bad, hot, cold...",
                        "Use: I am + a word.", "Pattern: I am + word (good, bad, hot, cold). Add thank you to be polite.")),
    Beat("doc_med", "Do you need medicine?", ("medicine",), "Say yes or no.", "medicine", "vocab_health", "Yes, please.", "Answer yes or no. Say: Yes, please. or: No, thank you.", judge="yes_no",
         hints=mk_hints("I asked a yes or no question. Do you need medicine?", "Answer with yes or no. You can add please or thank you.", "I do not hear yes or no.", "Start your answer with the word yes or the word no. Then you can add more words if you like.",
                        "Use: yes or no, then please or thank you.", "Short answers are fine. Start with yes or no, then add please or thank you.")),
    Beat("doc_pharm", "The pharmacy is near the hospital. Do you want to go now?", ("pharmacy", "hospital"), "Say yes or no.", "pharmacy", "vocab_places", "Yes, please.",
         "Answer yes or no. Say: Yes, please. or: No, thank you.", judge="yes_no",
         hints=mk_hints("I asked a yes or no question. Do you want to go now?", "Answer with yes or no. You can add please or thank you.", "I do not hear yes or no.", "Start your answer with the word yes or the word no. Then you can add more words if you like.",
                        "Use: yes or no, then please or thank you.", "Short answers are fine. Start with yes or no, then add please or thank you.")),
    Beat("close", "Thank you. Goodbye!"),
))

# ───────────────────────────── scene: job interview (B1) ─────────────────────────────
INTERVIEW = Scene("interview", "A job interview", "B1", (
    Beat("job_why", "Welcome to the interview! Why do you want to work in our company?", ("interview", "work", "company"), "Say why you want the job.", "company", "vocab_work", "I like your company.",
         "Give a reason. Example: I like your company. Any honest reason is fine.", judge="open", params={"min": 3},
         hints=mk_hints("Why do you want this job? Tell me a reason.", "Give one reason. Example: I want this job because ___.", "I do not hear a reason.",
                        "Your answer is very short. Write a full sentence with a reason.", "Use: I want this job because + reason.", "Pattern: I want this job because I like / need / want ___.")),
    Beat("job_exp", "Do you have experience? Tell me about it.", ("experience",), "Talk about your experience.", "experience", "vocab_work", "I have experience in a shop.",
         "Say where or how you have experience. Example: I have experience in a shop.", judge="open", params={"min": 3},
         hints=mk_hints("Tell me about your experience.", "Say one thing you did before, for work or at home. Example: I have experience in ___.", "Your answer is very short.",
                        "Write a full sentence about your experience.", "Use: I have experience in + place or job.", "Pattern: I have experience in + a place or a job, or: I do not have experience, but I want to learn.")),
    Beat("job_prob", "A friend has a problem. What is your solution?", ("problem", "solution"), "Give a solution.", "solution", "vocab_work", "I can help my friend.",
         "Say what you do to help. Example: I can help my friend.", judge="open", params={"min": 3},
         hints=mk_hints("A friend has a problem. What do you do?", "Say what you can do to help. Example: I can ___.", "Your answer is very short.", "Write a full sentence with what you can do.",
                        "Use: I can + a verb.", "Pattern: I can + verb (talk, work, wait...). It is a way to say what you are able to do.")),
    Beat("close", "Thank you for the interview. Goodbye!"),
))

SCENES: dict[str, Scene] = {s.id: s for s in (CAFE, SHOP, TRIP, CITY, DOCTOR, INTERVIEW)}
CAFE_LONDON = list(CAFE.beats)  # kept for tests/back-compat
PRAISE = {"minor_slip": "Good! Say please too. ", "ok": "Good! "}


# ───────────────────────────── word practice (fallback) ─────────────────────────────
def _word_forms(lemma: str) -> set[str]:
    forms = {lemma, lemma + "s", lemma + "es", lemma + "ed", lemma + "ing", lemma + "d", lemma + "er"}
    if lemma.endswith("y"):
        forms |= {lemma[:-1] + "ies", lemma[:-1] + "ied"}
    if lemma.endswith("e"):
        forms.add(lemma[:-1] + "ing")
    seed = next((s for s in lexicon_seeds() if s.lemma == lemma), None)
    return forms | set(seed.forms if seed else ())


def lab_beat(t: TargetWord) -> Beat:
    w = t.lemma
    kind = "n" if t.pos == "n" else "adj" if t.pos == "adj" else "v"
    idea = {"n": f'Think about "{w}": where do you see it? Say a short sentence.', "v": f'Think about "{w}": when do you do it? Say a short sentence.',
            "adj": f'Think about "{w}": what is it? Say a short sentence.'}[kind]
    pattern = {"n": "Patterns: I see a/the ___. / This is my ___.", "v": "Patterns: I can ___. / I want to ___.", "adj": "Patterns: It is ___. / This is ___."}[kind]
    ex_word = {"n": "cup" if w != "cup" else "book", "v": "eat" if w != "eat" else "drink", "adj": "hot" if w != "hot" else "cold"}[kind]  # never the target itself
    example = {"n": f'Example: "I see a {ex_word}."', "v": f'Example: "I can {ex_word}."', "adj": f'Example: "It is {ex_word}."'}[kind]
    model = {"n": f"I see the {w}.", "v": f"I can {w}.", "adj": f"It is {w}."}[kind]
    hints = {
        "form": (Hint(idea, f"Make a short sentence that uses the word “{w}”. {pattern}"),
                 Hint('You said “{said}”. I do not see the word "' + w + '".', f"Your sentence may be fine English, but it does not use the word “{w}”. Add “{w}” to your sentence."),
                 Hint(f'{example} Now use "{w}".', f"Make a very short sentence like the example, but put “{w}” in it. {pattern}")),
    }
    hints["language"] = (Hint("Please answer in English. " + idea, f"Make a short sentence in English that uses “{w}”. {pattern}"), hints["form"][1], hints["form"][2])
    return Beat(f"lab_{w}", f'Now the word "{w}". Say a sentence with it.', (w,), f'Use the word "{w}" in a sentence.', w, t.pos and f"vocab_{kind}", model,
                f"This is one easy sentence with the word. You can change the other words and make your own.", hints, "uses_word", {"lemma": w, "forms": _word_forms(w)})


# ───────────────────────────── planning ─────────────────────────────
@dataclass(frozen=True)
class Plan:
    scene_id: str
    title: str
    beats: tuple[Beat, ...]
    roleplay_words: tuple[str, ...]  # targets that appear naturally in the scene
    lab_words: tuple[str, ...]  # targets practised in short "word practice" beats


def plan_session(targets: list[TargetWord], cefr: str) -> Plan:
    lvl = LEVELS.index(cefr)
    eligible = [s for s in SCENES.values() if LEVELS.index(s.level) <= lvl]
    tl = {t.lemma for t in targets}
    scored = sorted(eligible, key=lambda s: (-len(tl & s.lemmas()), -(LEVELS.index(s.level)), s.id))
    best = scored[0]
    covered = [t for t in targets if t.lemma in best.lemmas()]
    if not covered:  # nothing fits: keep the learner's level-appropriate default scene only if there are no content words to drill
        pass
    lab_targets = [t for t in targets if t.lemma not in best.lemmas() and t.pos in CONTENT_POS][: 2 if covered else 3]
    if not covered and lab_targets:  # a pure word-practice session
        beats = (*(lab_beat(t) for t in lab_targets), Beat("close", "Very good! Goodbye!"))
        return Plan("word_practice", "Practise your new words", beats, (), tuple(t.lemma for t in lab_targets))
    beats = (*best.beats[:-1], *(lab_beat(t) for t in lab_targets), best.beats[-1])
    return Plan(best.id, best.title if not lab_targets else best.title + " + word practice", beats, tuple(t.lemma for t in covered), tuple(t.lemma for t in lab_targets))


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
YES_NO = re.compile(r"\b(yes|yeah|yep|sure|ok|okay|no|nope|please|thanks|thank|maybe|of course|there is|there are|not)\b")
NUMBER = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|few|couple|week|weeks|month|months)\b")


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


def _lang_or_form(text: str, is_known: Callable[[str], bool]) -> Feedback:
    return Feedback(is_correct=False, error_type="language" if _wrong_language(text, is_known) else "form")


def _judge_order(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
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
    return _lang_or_form(text, is_known)


def _judge_bill(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if BILL_OK.search(_fix_typos(plain, {"bill", "check", "receipt", "nothing"}, is_known)):
        return Feedback(is_correct=True)
    return _lang_or_form(text, is_known)


def _judge_pay(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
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
    return Feedback(is_correct=False, error_type="form")


def _tip(beat: Beat, plain: str) -> tuple[bool, str | None]:
    t, unless = beat.params.get("tip"), beat.params.get("tip_unless")
    if t and unless and not re.search(unless, plain):
        return True, t
    return False, None


def _judge_open(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    toks = TOKEN.findall(plain)
    if _wrong_language(text, is_known):
        return Feedback(is_correct=False, error_type="language")
    if len(toks) >= beat.params.get("min", 1):
        return Feedback(is_correct=True)
    return Feedback(is_correct=False, error_type="form")


def _judge_keywords(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    words = set(beat.params["words"])
    plain = _fix_typos(plain, words, is_known)
    if any(t in words for t in plain.split()):
        slip, tip = _tip(beat, plain)
        return Feedback(is_correct=True, minor_slip=slip, tip=tip)
    return _lang_or_form(text, is_known)


def _judge_yes_no(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    return Feedback(is_correct=True) if YES_NO.search(plain) else _lang_or_form(text, is_known)


def _judge_number(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if NUMBER.search(plain):
        slip, tip = _tip(beat, plain)
        return Feedback(is_correct=True, minor_slip=slip, tip=tip)
    return _lang_or_form(text, is_known)


def _judge_question(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if any(w in plain for w in beat.params["wh"]) and len(plain.split()) >= 3:
        return Feedback(is_correct=True)
    return _lang_or_form(text, is_known)


def _judge_uses_word(beat: Beat, plain: str, text: str, is_known: Callable[[str], bool]) -> Feedback:
    forms = set(beat.params["forms"])
    toks = plain.split()
    hit = any(t in forms for t in toks) or any(difflib.get_close_matches(t, [beat.params["lemma"]], n=1, cutoff=0.86) for t in toks if len(t) >= 4)
    if hit and len(toks) >= 2:
        return Feedback(is_correct=True)
    if hit:  # the word alone: understandable, but a sentence is the goal
        return Feedback(is_correct=True, minor_slip=True, tip=f"Tip: try a full sentence with “{beat.params['lemma']}”.")
    return _lang_or_form(text, is_known)


JUDGES = {"order": _judge_order, "bill": _judge_bill, "pay": _judge_pay, "open": _judge_open, "keywords": _judge_keywords,
          "yes_no": _judge_yes_no, "number": _judge_number, "question": _judge_question, "uses_word": _judge_uses_word}


def evaluate_reply(beat: Beat, text: str, is_known: Callable[[str], bool]) -> Feedback:
    if beat.tests is None:
        return Feedback(is_correct=True)
    return JUDGES[beat.judge or beat.id](beat, norm(text), text, is_known)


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
