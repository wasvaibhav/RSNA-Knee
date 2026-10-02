"""Free, offline report reader: multilingual keyword rules with negation and hedging.

The no-API alternative to the Claude extractor. It produces the same output
schema (status + grade + evidence per finding), so calibration on the gold
studies, soft targets and everything downstream work unchanged.

How a finding is detected, per sentence:
1. Concept match. Single-term findings (effusion, Baker's cyst, fracture...)
   need one term. Structure-specific findings (meniscus tear, compartment OA,
   ligament tear) need an anatomy term AND an abnormality term within a
   short distance in the same sentence.
2. Negation. A negation cue before the match ("no", "kein", "sin", "sem",
   "pas de", "senza", "geen"...) or an "intact/normal" cue right after it
   gives ``absent``. The scope stops at contrastive words ("but", "aber",
   "pero"...) and, after the match, at the next comma or conjunction.
3. Hedging. "possible / cannot be excluded / fraglich..." gives ``possible``;
   "likely / consistent with / vereinbar mit..." gives ``probable``.
4. Severity words give the grade (trace / mild / moderate / severe).
The most certain positive mention in the report wins; otherwise ``absent`` if
a finding was explicitly negated, else ``not_mentioned``.

Text is lower-cased and accent-stripped, so patterns are written without
accents. Patterns are substrings (no word boundaries) where German compounds
need it, e.g. "innenmeniskushinterhornriss".

Rules are less accurate than an LLM. Expect lower label AUC on the gold
studies. The calibration in targets.py corrects systematic biases (e.g. how
often "not mentioned" still means positive).
"""

from __future__ import annotations

import re
import unicodedata

from rsna_knee.labels.schema import LABEL_KEYS

RULES_VERSION = "rules-v1"

_ORDER = {"definite": 3, "probable": 2, "possible": 1}


def normalize(text: str) -> str:
    text = text.replace("ß", "ss").replace("ø", "o").replace("æ", "ae")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[ \t]+", " ", text.lower())


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in parts))


# ---------------------------------------------------------------- cues

NEG_PRE = _rx(
    r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bnegative for\b", r"\bfree of\b", r"\babsence of\b", r"\bnor\b",
    r"\bkein\w*", r"\bohne\b", r"\bnicht\b", r"\bsin\b", r"\bausencia\b", r"\bsem\b", r"\bnao\b",
    r"\bpas de\b", r"\bsans\b", r"\baucun\w*", r"\babsence\b", r"\bnon\b", r"\bsenza\b", r"\bassenza\b",
    r"\bgeen\b", r"\bzonder\b", r"\bniet\b", r"\byok\b", r"\bbrak\b", r"无|未见|なし|없",
)
# Same cues without "no": in Portuguese "no" means "in the" ("edema no condilo").
NEG_PRE_PT = re.compile(NEG_PRE.pattern.replace(r"(?:\bno\b)|", ""))
_PT_HINT = re.compile(r"(?:ção|ções|ões|ão)\b|\bnão\b|\bsem alteraç")

NEG_POST = _rx(
    r"\bintact", r"\bnormal", r"\bunremarkable", r"\bpreserved", r"\bnot (?:seen|identified|demonstrated|present|detected|visualized)",
    r"\babsent\b", r"\bruled out", r"\bexcluded", r"\bintakt", r"\bunauffallig", r"\bregelrecht", r"\bnicht nachweisbar",
    r"\bausgeschlossen", r"\bintegr[oae]", r"\bconservad", r"\bpreservad", r"\bsin alteracion", r"\bsem alteraco",
    r"\bnella norma", r"\bintatt", r"\bconserve", r"\bnormaal", r"\bgaaf", r"\bsaglam", r"\bnone\b",
)
# Contrastive words end a negation's scope: "no fracture, but bone bruise".
SCOPE_BREAK = _rx(
    r"\bbut\b", r"\bhowever\b", r"\balthough\b", r"\bwhereas\b", r"\baber\b", r"\bjedoch\b", r"\bpero\b",
    r"\bsin embargo\b", r"\bmas\b", r"\bporem\b", r"\bmais\b", r"\bcependant\b", r"\bma\b", r"\bmaar\b",
    r"\bechter\b", r"\bancak\b", r"\bfakat\b",
    # plain conjunctions also end the scope ("no effusion and an ACL tear")
    r"\band\b", r"\bund\b", r"\by\b", r"\bet\b", r"\ben\b", r"\be\b", r"\bve\b",
)
POSSIBLE = _rx(
    r"possibl", r"cannot be (?:excluded|ruled out)", r"can ?not be excluded", r"not (?:be )?excluded", r"may represent",
    r"questionabl", r"equivocal", r"suspicio", r"suspect", r"differential", r"indeterminate",
    r"fraglich", r"verdacht", r"nicht (?:sicher )?auszuschliessen", r"nicht sicher", r"moglich", r"eventuell", r"\bevtl",
    r"posibl", r"no se puede descartar", r"sospech", r"dudos", r"possivel", r"nao se pode excluir", r"suspeit", r"duvidos",
    r"possibile", r"non si puo escludere", r"sospett", r"dubbi", r"a confirmer", r"douteu",
    r"mogelijk", r"twijfel", r"verdenking", r"olasi", r"suphe", r"疑", r"可能",
)
PROBABLE = _rx(
    r"probabl", r"likely", r"consistent with", r"suggestive of", r"compatible with", r"in keeping with", r"suggest",
    r"wahrscheinlich", r"vereinbar", r"passend zu", r"im sinne", r"vermutlich", r"am ehesten",
    r"compatible", r"compativel", r"compatibile", r"sugestiv", r"sugerente", r"suggestiv", r"evocat",
    r"waarschijnlijk", r"passend bij", r"uyumlu",
)
GRADES = [  # checked in this order; first match wins
    ("trace", _rx(r"\btrace", r"minimal", r"\btiny", r"physiolog", r"\bspur", r"\bminim[aoe]", r"\bmini\b", r"geringst")),
    ("severe", _rx(r"\blarge", r"severe", r"marked", r"extensive", r"massive", r"complete", r"full.?thickness", r"high.?grade",
                   r"ausgepragt", r"ausgedehnt", r"\bgross", r"hochgradig", r"komplett", r"vollstandig", r"\bgrave", r"sever[oa]",
                   r"importante", r"marcad", r"massiv", r"volumin", r"complet[oa]", r"total", r"abondant", r"abundante",
                   r"grad[eo]? (?:iv|4|iii|3)\b")),
    ("moderate", _rx(r"moderate", r"\bmassig", r"mittelgradig", r"maessig", r"moderad", r"modere", r"moderat", r"matig",
                     r"\borta\b", r"grad[eo]? (?:ii|2)\b")),
    ("mild", _rx(r"\bsmall", r"\bmild", r"\bslight", r"\bklein", r"\bleicht", r"\bgering", r"pequen", r"\bleve\b", r"ligero",
                 r"\bpetit", r"\blieve", r"piccol", r"discret", r"\bklein", r"\bhafif", r"low.?grade", r"niedriggradig",
                 r"\bgrad[eo]? (?:i|1)\b", r"\bfocal")),
]

# ---------------------------------------------------------------- concepts

TEAR = (
    r"tear", r"\btorn", r"ruptur", r"ruptuur", r"disrupt", r"discontinu", r"insufficien", r"lesion", r"lasion", r"riss\b", r"gerissen",
    r"desgarr", r"rotura", r"\broto\b", r"lesao", r"dechir", r"rottur", r"lesione", r"scheur", r"lesie", r"yirt", r"fissur",
    r"撕裂", r"断裂", r"損傷", r"断裂", r"파열",
)
LIGAMENT_ABN = TEAR + (
    r"sprain", r"zerrung", r"distorsi", r"esguince", r"entorse", r"distors", r"verstuik", r"burkul", r"partial", r"teilruptur",
    r"elongat", r"overstretch", r"uberdehn",
)
LIGAMENT_SOFT = (r"edema", r"oedem", r"\bodem", r"thicken", r"verdick", r"engros", r"espessa", r"ispessi", r"mucoid", r"mukoid",
                 r"degenerat", r"high signal", r"signal (?:abnormal|alteration|increase)", r"signalanhebung")
MENISCUS_ABN = TEAR + (
    r"flap", r"bucket", r"korbhenkel", r"asa de (?:balde|cubo)", r"anse de seau", r"manico di secchio", r"emmerhengsel",
    r"radial", r"horizontal", r"complex", r"komplex", r"macerat", r"extru", r"root (?:tear|avulsion)", r"wurzel",
    r"parrot", r"lappen", r"displac", r"luxier",
)
MENISCUS_SOFT = (r"degenerat", r"intrasubstan", r"mukoid", r"mucoid", r"signal", r"grade (?:i|ii|1|2)\b", r"\bgrad (?:i|ii|1|2)\b")
OA = (
    r"osteoarthr", r"arthros", r"artros", r"artrose", r"osteoartr", r"gonarthr", r"chondropath", r"condropat", r"chondromalac",
    r"condromalac", r"chondrolys", r"chondral (?:loss|defect|thinning|fissur|lesion|damage|wear)",
    r"cartilag\w* (?:loss|thinning|defect|damage|wear|fissur|lesion|degenerat|irregular)",
    r"(?:loss|thinning|defect|degeneration) of (?:the )?(?:\w+ )?cartilag",
    r"knorpel\w*(?:schaden|verlust|ausdunnung|defekt|lasion|glatze|degenerat|alteration|irregular|ulzer)",
    r"cartilag\w* (?:perdida|adelgaz|defect|lesion)", r"perda (?:de )?cartilag", r"perte cartilag", r"amincissement cartilag",
    r"pincement", r"osteophyt", r"osteofit", r"joint space narrow", r"gelenkspaltverschmal", r"verschmalerung des gelenkspalt",
    r"subchondral (?:sclerosis|cyst|sklerose|zyste)", r"geode", r"kraakbeen\w*(?:verlies|schade|defect)", r"kikirdak",
    r"degenerative (?:change|joint)", r"degenerative veranderung", r"cambios degenerativos", r"alteracoes degenerativas",
    r"changements degeneratifs", r"alterazioni degenerative",
)
TRI = (r"tricompartment", r"trikompartiment", r"tricompartiment", r"tricompartimental", r"pangonarthros", r"all (?:three )?compartments",
       r"alle(?:n)? (?:drei )?kompartiment", r"three.compartment")
COMPARTMENT_MEDIAL = (
    r"medial\w* (?:femorotibial|tibiofemoral|femoro.?tibial|compartment|kompartiment|gelenkspalt|femoral condyle|femurcondyl|"
    r"femurkondyl|tibial plateau|tibiaplateau|joint (?:space|line)|tibia|femur|condyl|kondyl|plateau|hemi)",
    r"femoro.?tibial\w* (?:medial|interne)", r"tibio.?femoral\w* medial",
    r"(?:gonarthros|arthros|artros|osteoarthr|chondropath)\w* (?:\w+ )?medial", r"medial\w* (?:gonarthros|arthros|artros|osteoarthr)", r"compartimento (?:femorotibial |femoro.tibial )?medial",
    r"compartiment (?:femoro.?tibial )?(?:medial|interne)", r"condilo femoral medial", r"meseta tibial medial",
    r"condilo femorale mediale", r"condyle (?:femoral )?(?:medial|interne)", r"plateau tibial (?:medial|interne)",
    r"mediaal compartiment", r"mediale (?:femurcondyl|tibiaplateau|compartiment)", r"innen\w*kompartiment", r"\bmfc\b", r"\bmtp\b",
    r"内侧", r"内側",
)
COMPARTMENT_LATERAL = tuple(
    p.replace("medial", "lateral").replace("interne", "externe").replace("mediaal", "lateraal").replace("innen", "aussen")
    for p in COMPARTMENT_MEDIAL if p not in (r"\bmfc\b", r"\bmtp\b", r"内侧", r"内側")
) + (r"\blfc\b", r"\bltp\b", r"外侧", r"外側")
PATELLOFEMORAL = (
    r"patell", r"femoropatell", r"patellofemor", r"femoro.?patell", r"retropatell", r"trochle", r"rotul", r"patelofemor",
    r"femoro.?rotul", r"kniescheib", r"knieschijf", r"diz kapag", r"髌", r"膝蓋",
)

ANATOMY = {
    "acl": (r"\bacl\b", r"anterior cruciate", r"\blca\b", r"\blcae\b", r"cruzado anterior", r"cruciato anteriore",
            r"crociato anteriore", r"croise anterieur", r"vorder\w* kreuzband", r"\bvkb", r"kreuzband", r"voorste kruisband", r"on capraz",
            r"前十字", r"前交叉", r"전방십자"),
    "mcl": (r"\bmcl\b", r"medial collateral", r"tibial collateral", r"\blcm\b", r"colateral medial", r"collaterale mediale",
            r"collateral medial", r"collaterale interno", r"lateral interne", r"innenband", r"mediale\w* seitenband", r"mediale collaterale band",
            r"binnenband", r"ic yan bag", r"内侧副韧带", r"内側側副靱帯"),
    "medial_meniscus": (r"medial\w* menisc", r"menisc\w* medial", r"innenmenisk", r"menisco medial", r"menisque (?:medial|interne)",
                        r"mediale menisc", r"ic menisk", r"medial menisk", r"内侧半月板", r"内側半月板", r"\bim\b(?= ?(?:hinterhorn|vorderhorn|korper|riss))",
                        r"(?:medial|lateral)\w* (?:and|und|y|e|et|en) (?:medial|lateral)\w* menisc", r"both menisc", r"beide(?:n)? menisk",
                        r"ambos meniscos", r"deux menisques", r"entrambi i menischi"),
    "lateral_meniscus": (r"lateral\w* menisc", r"menisc\w* lateral", r"aussenmenisk", r"menisco lateral", r"menisque (?:lateral|externe)",
                         r"laterale menisc", r"dis menisk", r"lateral menisk", r"外侧半月板", r"外側半月板", r"\bam\b(?= ?(?:hinterhorn|vorderhorn|korper|riss))",
                         r"(?:medial|lateral)\w* (?:and|und|y|e|et|en) (?:medial|lateral)\w* menisc", r"both menisc", r"beide(?:n)? menisk",
                         r"ambos meniscos", r"deux menisques", r"entrambi i menischi"),
}

SINGLE = {
    "effusion": (r"effusion", r"erguss", r"derrame", r"epanchement", r"versamento", r"hydrops", r"hydrarthros", r"h(?:a)?emarthros",
                 r"lipoh(?:a)?emarthros", r"gewrichtsvocht", r"\bvocht", r"efuzyon", r"sivi", r"积液", r"関節液", r"삼출",
                 r"joint fluid", r"intra.?articular fluid", r"fluid (?:in|within) the (?:joint|suprapatellar)", r"liquido articular",
                 r"liquide articulaire", r"liquido intra.?articolare", r"gelenkflussigkeit", r"flussigkeit im gelenk"),
    "synovitis": (r"synovit", r"sinovit", r"synovial\w* (?:thicken|prolifera|hypertroph|enhanc|verdick)", r"synovialis\w*verdick",
                  r"synovialit", r"hoffa\w*.{0,20}(?:synovit|edema|oedem|odem|inflam)", r"effusion.?synovitis", r"synovite", r"滑膜炎"),
    "bakers_cyst": (r"baker", r"popliteal\w* cyst", r"poplitealzyst", r"kniekehlenzyst", r"popliteo", r"poplitea", r"poplite",
                    r"semimembranos\w*.{0,15}gastrocnem", r"gastrocnem\w*.{0,15}semimembranos", r"popliteale cyst", r"腘窝囊肿", r"膝窩囊胞"),
    "fracture": (r"fractur", r"fraktur", r"fratur", r"frattur", r"\bfx\b", r"breuk", r"kirik", r"avuls", r"segond",
                 r"insufficiency fracture", r"\bsonk\b", r"\bsifk\b", r"骨折", r"골절"),
}
CONTUSION_HARD = (r"contusi", r"kontusion", r"bone bruis", r"\bbruis", r"contusao", r"knochenprellung", r"kneuzing", r"骨挫伤", r"骨挫傷")
CONTUSION_SOFT = (r"marrow (?:edema|oedema)", r"bone (?:marrow )?(?:edema|oedema)", r"knochenmark\w*odem", r"knochenodem",
                  r"edema (?:oseo|osseo|da medula|medular)", r"oedeme (?:osseux|medullaire)", r"beenmerg\w*oedeem", r"kemik iligi odem",
                  r"骨髓水肿", r"骨髄浮腫")
# Marrow edema next to these is degenerative or fracture-related, not a contusion.
CONTUSION_DOWNGRADE = _rx(r"degenerat", r"subchondral", r"reactiv", r"reaktiv", r"arthros", r"osteoarthr", r"artros", r"fractur",
                          r"fraktur", r"fratur", r"frattur", r"insufficien", r"\bsonk", r"\bsifk", r"stress")
POSTOP = _rx(r"reconstruct", r"rekonstrukt", r"plastik", r"plasty", r"plastia", r"\bgraft", r"transplant", r"menisc\w*ectom",
             r"menisektom", r"meniscectom", r"arthroplast", r"prothes", r"prosthes", r"\bs/p\b", r"status post", r"\bz\.? ?n\.",
             r"reconstruccion", r"reconstrucao", r"ricostruzion", r"ligamentoplast", r"hardware", r"interference screw", r"bohrkanal",
             r"tibial tunnel", r"femoral tunnel")
LIMITED = _rx(r"limited", r"motion artifact", r"bewegungsartefakt", r"artefact", r"artefacto", r"artefatto", r"non.?diagnostic",
              r"eingeschrankt", r"suboptimal")

_SENT_SPLIT = re.compile(r"(?<!\d)[.;!?\n。；！？]+(?!\d)")
MAX_GAP = 80  # chars allowed between anatomy and abnormality terms

_C = {k: _rx(*v) for k, v in {**ANATOMY, **SINGLE}.items()}
_TEAR, _LIG_ABN, _LIG_SOFT = _rx(*TEAR), _rx(*LIGAMENT_ABN), _rx(*LIGAMENT_SOFT)
_MEN_ABN, _MEN_SOFT = _rx(*MENISCUS_ABN), _rx(*MENISCUS_SOFT)
_OA, _TRI = _rx(*OA), _rx(*TRI)
_COMP = {"medial_oa": _rx(*COMPARTMENT_MEDIAL), "lateral_oa": _rx(*COMPARTMENT_LATERAL), "pf_oa": _rx(*PATELLOFEMORAL)}
_CONT_HARD, _CONT_SOFT = _rx(*CONTUSION_HARD), _rx(*CONTUSION_SOFT)


def _pairs(sent: str, anat: re.Pattern, finding: re.Pattern) -> list[tuple[int, int]]:
    """Spans covering an anatomy match and a nearby finding match."""
    spans = []
    for a in anat.finditer(sent):
        best = None
        for f in finding.finditer(sent):
            gap = max(f.start() - a.end(), a.start() - f.end(), 0)
            if gap <= MAX_GAP and (best is None or gap < best[0]):
                best = (gap, min(a.start(), f.start()), max(a.end(), f.end()))
        if best:
            spans.append(best[1:])
    return spans


def _grade(sent: str, start: int, end: int) -> str:
    window = sent[max(0, start - 50) : end + 50]
    for name, rx in GRADES:
        if rx.search(window):
            return name
    return "unspecified"


def _status(sent: str, start: int, end: int, neg_pre: re.Pattern = NEG_PRE) -> str:
    pre = sent[max(0, start - 60) : start]
    breaks = list(SCOPE_BREAK.finditer(pre))
    if breaks:
        pre = pre[breaks[-1].end() :]
    post = re.split(r"[,:(]|\b(?:and|und|y|et|en|e|but|aber|pero|mas|mais|ma|maar)\b", sent[end : end + 40], maxsplit=1)[0]
    if neg_pre.search(pre) or NEG_POST.search(post):
        return "absent"
    around = sent[max(0, start - 60) : end + 40]
    if POSSIBLE.search(around):
        return "possible"
    if PROBABLE.search(around):
        return "probable"
    return "definite"


def _mentions(sent: str, key: str) -> list[tuple[int, int, str | None]]:
    """(start, end, status cap) for each mention of finding ``key`` in a sentence."""
    if key in ("acl", "mcl"):
        hard = [(s, e, None) for s, e in _pairs(sent, _C[key], _LIG_ABN)]
        soft = [(s, e, "probable") for s, e in _pairs(sent, _C[key], _LIG_SOFT)]
        bare = [(m.start(), m.end(), "bare") for m in _C[key].finditer(sent)]  # for "ACL intact"
        return hard or soft or bare
    if key in ("medial_meniscus", "lateral_meniscus"):
        hard = [(s, e, None) for s, e in _pairs(sent, _C[key], _MEN_ABN)]
        soft = [(s, e, "possible") for s, e in _pairs(sent, _C[key], _MEN_SOFT)]
        bare = [(m.start(), m.end(), "bare") for m in _C[key].finditer(sent)]
        return hard or soft or bare
    if key in _COMP:
        if _TRI.search(sent):
            m = _TRI.search(sent)
            return [(m.start(), m.end(), None)]
        spans = [(s, e, None) for s, e in _pairs(sent, _COMP[key], _OA)]
        if not spans and key != "pf_oa" and not any(_COMP[k].search(sent) for k in _COMP):
            # OA without a compartment: weak evidence for each tibiofemoral side.
            spans = [(m.start(), m.end(), "possible") for m in _OA.finditer(sent)]
        return spans
    if key == "contusion":
        hard = [(m.start(), m.end(), None) for m in _CONT_HARD.finditer(sent)]
        cap = "possible" if CONTUSION_DOWNGRADE.search(sent) else "probable"
        return hard or [(m.start(), m.end(), cap) for m in _CONT_SOFT.finditer(sent)]
    return [(m.start(), m.end(), None) for m in _C[key].finditer(sent)]


def _cap(status: str, cap: str | None) -> str:
    if cap is None or status == "absent" or status not in _ORDER or cap not in _ORDER:
        return status
    return status if _ORDER[status] <= _ORDER[cap] else cap


def extract_rules(report: str) -> dict:
    """Same schema as the LLM extractor (see schema.output_schema)."""
    neg_pre = NEG_PRE_PT if _PT_HINT.search((report or "").lower()) else NEG_PRE
    text = normalize(report or "")
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    findings = {}
    for key in LABEL_KEYS.values():
        best, negated = None, None
        for sent in sentences:
            for start, end, cap in _mentions(sent, key):
                while end < len(sent) and sent[end].isalnum():  # finish a partly matched word
                    end += 1
                status = _status(sent, start, end, neg_pre)
                if cap == "bare":  # structure named with no abnormality: only a negation counts
                    if status == "absent" and negated is None:
                        negated = sent
                    continue
                status = _cap(status, cap)
                if status == "absent":
                    negated = negated or sent
                    continue
                grade = _grade(sent, start, end)
                if key == "effusion" and grade == "trace" and status == "definite":
                    status = "probable"
                if best is None or _ORDER[status] > _ORDER[best[0]]:
                    best = (status, grade, sent)
        if best:
            status, grade, sent = best
            findings[key] = {"evidence": " ".join(sent.split()[:30]), "status": status, "grade": grade}
        elif negated:
            findings[key] = {"evidence": " ".join(negated.split()[:30]), "status": "absent", "grade": "none"}
        else:
            findings[key] = {"evidence": "", "status": "not_mentioned", "grade": "none"}
    return {
        "language": "und",
        "postoperative": bool(POSTOP.search(text)),
        "limited_exam": bool(LIMITED.search(text)),
        "findings": findings,
    }
