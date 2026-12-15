"""Curated English seed lexicon (the CEFR source of truth for the synthetic catalog and the critic).

Format of ``CONTENT``: lemma|kind|class|level|topic|extra forms (comma separated).
  kind: n (noun) | adj | v (verb) | adv | conj;  class for nouns: ct (countable) | unc (uncountable)
  verbs: the first extra form is the canonical (3rd-person) form; all listed forms are valid surface forms.
Levels are hand-assigned (mentor-style override of Zipf bands).
"""
from __future__ import annotations

from dataclasses import dataclass

LEVELS = ["A1", "A2", "B1", "B2"]

CONTENT = """
coffee|n|unc|A1|food_cafe|
tea|n|unc|A1|food_cafe|
milk|n|unc|A1|food_cafe|
water|n|unc|A1|food_cafe|
sugar|n|unc|A1|food_cafe|
bread|n|unc|A1|food_cafe|
sandwich|n|ct|A1|food_cafe|
cake|n|ct|A1|food_cafe|
juice|n|unc|A1|food_cafe|
beer|n|unc|A1|food_cafe|
wine|n|unc|A1|food_cafe|
bill|n|ct|A1|food_cafe|
fork|n|ct|A1|food_cafe|
spoon|n|ct|A1|food_cafe|
glass|n|ct|A1|food_cafe|
plate|n|ct|A1|food_cafe|
cup|n|ct|A1|food_cafe|
table|n|ct|A1|food_cafe|
waiter|n|ct|A1|food_cafe|
menu|n|ct|A1|food_cafe|
breakfast|n|unc|A1|food_cafe|
lunch|n|unc|A1|food_cafe|
dinner|n|unc|A1|food_cafe|
cheese|n|unc|A1|food_market|
chicken|n|unc|A1|food_market|
fish|n|unc|A1|food_market|
rice|n|unc|A1|food_market|
salad|n|ct|A1|food_market|
fruit|n|unc|A1|food_market|
meat|n|unc|A1|food_market|
egg|n|ct|A1|food_market|
apple|n|ct|A1|food_market|
orange|n|ct|A1|food_market|
bag|n|ct|A1|food_market|
price|n|ct|A1|food_market|
money|n|unc|A1|food_market|
dollar|n|ct|A1|food_market|
card|n|ct|A1|food_market|
cash|n|unc|A1|food_market|
house|n|ct|A1|places|
street|n|ct|A1|places|
city|n|ct|A1|places|cities
shop|n|ct|A1|places|
market|n|ct|A1|places|
bank|n|ct|A1|places|
friend|n|ct|A1|people|
family|n|ct|A1|people|families
mother|n|ct|A1|people|
father|n|ct|A1|people|
brother|n|ct|A1|people|
sister|n|ct|A1|people|
boy|n|ct|A1|people|
girl|n|ct|A1|people|
man|n|ct|A1|people|men
woman|n|ct|A1|people|women
book|n|ct|A1|things|
car|n|ct|A1|things|
day|n|ct|A1|time|
night|n|ct|A1|time|
morning|n|ct|A1|time|
good|adj|-|A1|adjectives|
bad|adj|-|A1|adjectives|
big|adj|-|A1|adjectives|
small|adj|-|A1|adjectives|
cheap|adj|-|A1|adjectives|
expensive|adj|-|A1|adjectives|
cold|adj|-|A1|adjectives|
hot|adj|-|A1|adjectives|
new|adj|-|A1|adjectives|
nice|adj|-|A1|adjectives|
want|v|-|A1|verbs_core|wants,want
have|v|-|A1|verbs_core|has,have
go|v|-|A1|verbs_core|goes,go,going
be|v|-|A1|verbs_core|is,am,are,be
do|v|-|A1|verbs_core|does,do,doesn't,don't
eat|v|-|A1|verbs_core|eats,eat
drink|v|-|A1|verbs_core|drinks,drink
take|v|-|A1|verbs_core|takes,take
pay|v|-|A1|verbs_core|pays,pay
speak|v|-|A1|verbs_core|speaks,speak
need|v|-|A1|verbs_core|needs,need
live|v|-|A1|verbs_core|lives,live
make|v|-|A1|verbs_core|makes,make
buy|v|-|A1|verbs_core|buys,buy
cost|v|-|A1|verbs_core|costs,cost
like|v|-|A1|verbs_core|likes,like
can|v|-|A1|verbs_core|can
tip|n|ct|A2|food_cafe|
pharmacy|n|ct|A2|places|pharmacies
hospital|n|ct|A2|places|
hotel|n|ct|A2|travel|
airport|n|ct|A2|travel|
ticket|n|ct|A2|travel|
trip|n|ct|A2|travel|
room|n|ct|A2|travel|
key|n|ct|A2|travel|
booking|n|ct|A2|travel|
train|n|ct|A2|travel|
bus|n|ct|A2|travel|buses
station|n|ct|A2|travel|
doctor|n|ct|A2|health|
medicine|n|unc|A2|health|
clothes|n|unc|A2|things|
shirt|n|ct|A2|things|
shoes|n|ct|A2|things|
week|n|ct|A2|time|
month|n|ct|A2|time|
year|n|ct|A2|time|
holiday|n|ct|A2|time|holidays
yesterday|adv|-|A2|time|
always|adv|-|A2|time|
never|adv|-|A2|time|
travel|v|-|A2|verbs_travel|travels,travel
arrive|v|-|A2|verbs_travel|arrives,arrive
leave|v|-|A2|verbs_travel|leaves,leave
come|v|-|A2|verbs_travel|comes,come
wait|v|-|A2|verbs_travel|waits,wait
ask|v|-|A2|verbs_travel|asks,ask
bring|v|-|A2|verbs_travel|brings,bring
return|v|-|A2|verbs_travel|returns,return
prefer|v|-|A2|verbs_travel|prefers,prefer
start|v|-|A2|verbs_travel|starts,start
should|v|-|A2|verbs_travel|should
although|conj|-|B1|connectors|
while|conj|-|B1|connectors|
still|adv|-|B1|connectors|
however|adv|-|B1|connectors|
company|n|ct|B1|work|companies
interview|n|ct|B1|work|
experience|n|unc|B1|work|
help|n|unc|B1|work|
problem|n|ct|B1|work|
solution|n|ct|B1|work|
environment|n|ct|B1|work|
manage|v|-|B1|verbs_work|manages,manage
remember|v|-|B1|verbs_work|remembers,remember
decide|v|-|B1|verbs_work|decides,decide
discuss|v|-|B1|verbs_work|discusses,discuss
complain|v|-|B1|verbs_work|complains,complain
improve|v|-|B1|verbs_work|improves,improve
would|v|-|B1|verbs_work|would
development|n|unc|B2|abstract|
field|n|ct|B2|abstract|
achievement|n|ct|B2|abstract|
range|n|ct|B2|abstract|
sustainable|adj|-|B2|abstract|
essential|adj|-|B2|abstract|
develop|v|-|B2|verbs_abstract|develops,develop
achieve|v|-|B2|verbs_abstract|achieves,achieve
suggest|v|-|B2|verbs_abstract|suggests,suggest
require|v|-|B2|verbs_abstract|requires,require
"""

# closed classes — all A1
FUNCTION_WORDS = {
    "det": "a an the this that these those my your his her our their some any no",
    "pr": "in on at with by for to from of about under after before near",
    "prn": "i you he she it we they me him them us",
    "cnjcoo": "and or but because so",
    "adv": "not very much more little also now today tomorrow here there too then just really well",
    "itg": "what who which how where when why many",
    "num": "one two three four five six seven eight nine ten twenty thirty hundred",
    "ij": "hello hi goodbye thanks thank sorry yes please welcome",
}

# Tutor-only vocabulary: allowed at A1 in tutor speech (critic lexicon) but NOT part of the learner catalog,
# so adding it never changes lexeme indices / retrains the model.
TUTOR_EXTRA = """
think|v|-|A1|tutor|thinks,think
use|v|-|A1|tutor|uses,use
look|v|-|A1|tutor|looks,look
keep|v|-|A1|tutor|keeps,keep
stop|v|-|A1|tutor|stops,stop
say|v|-|A1|tutor|says,say,said
ask|v|-|A1|tutor|asks,ask,asked
add|v|-|A1|tutor|adds,add
choose|v|-|A1|tutor|chooses,choose
call|v|-|A1|tutor|calls,call
hear|v|-|A1|tutor|hears,hear
see|v|-|A1|tutor|sees,see
pattern|n|ct|A1|tutor|
paper|n|ct|A1|tutor|
idea|n|ct|A1|tutor|
way|n|ct|A1|tutor|ways
thing|n|ct|A1|tutor|
hand|n|ct|A1|tutor|
tell|v|-|A1|tutor|tells,tell
start|v|-|A1|tutor|starts,start
name|n|ct|A1|tutor|
question|n|ct|A1|tutor|
place|n|ct|A1|tutor|
number|n|ct|A1|tutor|
job|n|ct|A1|tutor|
reason|n|ct|A1|tutor|
example|n|ct|A1|tutor|
verb|n|ct|A1|tutor|
short|adj|-|A1|tutor|
sentence|n|ct|A1|tutor|
bridge|n|ct|A2|tutor|
work|v|-|A2|tutor|works,work
left|adv|-|A2|tutor|
right|adv|-|A2|tutor|
straight|adv|-|A2|tutor|
try|v|-|A1|tutor|tries,try
read|v|-|A1|tutor|reads,read
word|n|ct|A1|tutor|
letter|n|ct|A1|tutor|
answer|n|ct|A1|tutor|
visit|n|ct|A1|tutor|
scene|n|ct|A1|tutor|
drink_n|n|ct|A1|tutor|
cafe|n|ct|A1|tutor|
"""
TUTOR_FUNCTION = ("if english started politely other almost great perfect again anything else next very good let's it's that's here's i'm you're what's "
                  "isn't aren't don't doesn't right wrong first")

# Mentor-style skill rule table: lemma overrides first, then POS, then tag patterns, then topic skill.
LEMMA_SKILL = {"be": "to_be", "can": "modals_can", "should": "modals_should", "would": "conditionals",
               "although": "connectors", "while": "connectors", "however": "connectors", "still": "connectors", "do": "present_simple"}
POS_SKILL = {"det": "articles", "num": "numbers", "itg": "questions_basic", "ij": "greetings", "pr": "prepositions",
             "prn": "pronouns", "cnjcoo": "conjunctions"}

# skill -> (CEFR level, prerequisite skill | None)
SKILLS: dict[str, tuple[str, str | None]] = {
    "greetings": ("A1", None), "articles": ("A1", None), "plural_nouns": ("A1", "articles"),
    "countable_uncountable": ("A1", "articles"), "numbers": ("A1", None), "questions_basic": ("A1", "to_be"),
    "to_be": ("A1", None), "present_simple": ("A1", "to_be"), "prepositions": ("A1", None), "pronouns": ("A1", None),
    "conjunctions": ("A1", None), "adjectives": ("A1", None), "modals_can": ("A1", "present_simple"),
    "vocab_function_words": ("A1", None), "vocab_food_cafe": ("A1", None), "vocab_food_market": ("A1", None),
    "vocab_places": ("A1", None), "vocab_people": ("A1", None), "vocab_things": ("A1", None), "vocab_time": ("A1", None),
    "vocab_adjectives": ("A1", "adjectives"), "vocab_verbs_core": ("A1", "present_simple"),
    "vocab_travel": ("A2", "vocab_places"), "vocab_health": ("A2", None), "vocab_verbs_travel": ("A2", "present_simple"),
    "past_simple": ("A2", "present_simple"), "future_going_to": ("A2", "present_simple"), "comparatives": ("A2", "adjectives"),
    "there_is_are": ("A2", "to_be"), "adverbs_frequency": ("A2", "present_simple"), "have_to": ("A2", "present_simple"),
    "modals_should": ("A2", "modals_can"),
    "present_perfect": ("B1", "past_simple"), "past_continuous": ("B1", "past_simple"), "conditionals_first": ("B1", "future_going_to"),
    "connectors": ("B1", None), "passive_voice": ("B1", "past_simple"), "conditionals": ("B1", "conditionals_first"),
    "vocab_work": ("B1", None), "vocab_verbs_work": ("B1", "present_simple"),
    "conditionals_second_third": ("B2", "conditionals_first"), "reported_speech": ("B2", "past_simple"),
    "relative_clauses": ("B2", "connectors"), "vocab_abstract": ("B2", None), "vocab_verbs_abstract": ("B2", "present_simple"),
}


@dataclass(frozen=True)
class Seed:
    lemma: str
    pos: str
    gender: str  # for nouns: "ct" | "unc" (kept as `gender` column name for schema stability)
    level: str
    topic: str
    forms: tuple[str, ...]
    lexeme_string: str


def _plural(w: str) -> str:
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def _parse(lines: str, catalog: bool) -> list[Seed]:
    out: list[Seed] = []
    for line in lines.strip().splitlines():
        lemma, kind, cls, level, topic, extra = line.split("|")
        extra_forms = tuple(x for x in extra.split(",") if x)
        surface = lemma.replace("_n", "") if lemma.endswith("_n") else lemma
        if kind == "n":
            if cls == "unc":
                forms = (surface,)
            else:
                forms = (surface, *(extra_forms or (_plural(surface),)))
            ls = f"{surface}/{surface}<n><{cls}><sg>"
        elif kind == "adj":
            forms, ls = (surface, *extra_forms), f"{surface}/{surface}<adj>"
        elif kind == "v":
            canon = extra_forms[0] if extra_forms else surface
            forms = (surface, *extra_forms)
            tag = "<vbser>" if surface == "be" else ("<vbmod>" if surface in ("can", "should", "would") else "<vblex>")
            ls = f"{canon}/{surface}{tag}<pri><p3><sg>"
        else:
            forms, ls = (surface, *extra_forms), f"{surface}/{surface}<{kind}>"
        out.append(Seed(surface, kind, cls if kind == "n" else "-", level, topic, tuple(dict.fromkeys(forms)), ls))
    return out


def content_seeds() -> list[Seed]:
    return _parse(CONTENT, True)


def function_seeds() -> list[Seed]:
    out: list[Seed] = []
    seen: set[str] = set()
    for pos, words in FUNCTION_WORDS.items():
        for w in words.split():
            if w in seen:
                continue
            seen.add(w)
            out.append(Seed(w, pos, "-", "A1", "function_words", (w,), f"{w}/{w}<{pos}>"))
    return out


def all_seeds() -> list[Seed]:
    return content_seeds() + function_seeds()


def lexicon_seeds() -> list[Seed]:
    """Seeds for the CEFR lexicon files used by the critic = catalog seeds + tutor-only vocabulary."""
    extra = _parse(TUTOR_EXTRA, False)
    for w in TUTOR_FUNCTION.split():
        extra.append(Seed(w, "adv", "-", "A1", "tutor", (w,), w))
    return all_seeds() + extra
