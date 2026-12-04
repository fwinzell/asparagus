#!/usr/bin/env python3
"""Synthetic brain MRI radiology report generator.
Usage: python gen_reports.py -n 100 --seed 1 --outdir reports [--weights normal=3,infarct_old=2]
Each report is written as report_0001.txt ... Also writes labels.csv (file, primary, secondary).
"""
import argparse, csv, os, random

R = random.Random()
ch = lambda x: R.choice(x)
def side(): return ch(["right", "left"])
def opp(s): return "left" if s == "right" else "right"
def size(lo, hi): return round(R.uniform(lo, hi), 1)
def mm(lo, hi): return R.randint(lo, hi)

LOBES = ["frontal", "parietal", "temporal", "occipital"]
def lobe(): return ch(LOBES)
def lobes2():
    a, b = R.sample(LOBES, 2); return f"{a}/{b}"

SEQ = [
 "Sagittal T1 and axial T2, FLAIR, and diffusion-weighted images are obtained.",
 "Sagittal FLAIR and coronal T2-weighted images are supplemented by axial T1, T2, and FLAIR images.",
 "Axial T1, T2, FLAIR, DWI, and susceptibility-weighted images are obtained, along with a sagittal T1 MPRAGE.",
 "Multiplanar T1, T2, and FLAIR images are obtained without intravenous contrast.",
 "Sagittal T1, axial T2, FLAIR, DWI, and gradient echo images are obtained.",
 "Axial and coronal T2, axial FLAIR, DWI, and SWI sequences are obtained.",
]
SEQ_CONTRAST = [
 "Multiplanar T1, T2, and FLAIR images are obtained before and after intravenous gadolinium administration.",
 "Axial T2, FLAIR, and DWI images are obtained, along with pre- and post-contrast T1-weighted images in three planes.",
 "Sagittal T1 MPRAGE, axial T2, FLAIR, and DWI sequences are obtained, followed by post-gadolinium T1 imaging.",
]
PRIOR_NONE = ["No previous studies are made available for review.",
              "No prior studies are available for comparison.",
              "No previous examinations are available for review."]
ADDENDUM = " At such time that a previous study becomes available, an addendum will be issued."

# ---- normal-background sentences (used when not contradicted) ----
BG_ORB = ["The orbits are unremarkable.", "The visualized orbits are unremarkable.", "The globes and retrobulbar structures are normal."]
BG_SIN = ["The visualized paranasal sinuses and mastoid air cells are clear.",
          "The mastoid air cells are clear. The visualized paranasal sinuses are unremarkable.",
          "The visualized portions of the paranasal sinuses are clear."]
BG_VESS = ["Flow voids of the major intracranial arteries are preserved.",
           "The major intracranial vascular flow voids are normal."]
BG_BS = ["There is no evidence of focal defects identified within the brainstem at any level.",
         "The brainstem and cerebellum are normal in signal and morphology."]
BG_NOMASS = ["There is no hemorrhage, mass, or midline shift.", "There is no intracranial hemorrhage, mass, or mass effect.",
             "No abnormal extra-axial fluid collection is present."]
BG_DWI = ["There is no restricted diffusion to suggest acute infarction.", "Diffusion-weighted images show no evidence of acute infarction."]

# ---- pathology modules: each returns dict(f=findings list, i=impression list, h=history pool, contrast=bool, excl=set) ----
def normal():
    return dict(f=["The brain parenchyma demonstrates normal signal intensity and morphology for the patient's age.",
                   ch(BG_DWI), ch(BG_NOMASS),
                   "The ventricles, sulci, and basal cisterns are normal in size and configuration."],
                i=["Normal MRI of the brain."],
                h=["Dizziness.", "Headaches.", "Syncope.", "Tinnitus.", "Vertigo.", "Screening.", "Migraine."],
                excl={"all"}, bg=True)

def infarct_old():
    s = side(); l = lobes2()
    return dict(f=[f"There has been extensive tissue loss in the {s} {l} region due to an old insult, presumably an ischemic event, with ex vacuo prominence of the {s} lateral ventricle.",
                   ch([f"There is wallerian degeneration of the {s} corticospinal tract and cerebral peduncle as further corroboration that this is an old insult.", ""])],
                i=[f"Remote {s} {l} infarct with ex vacuo prominence of the {s} lateral ventricle."],
                h=["Headaches.", "Weakness.", "Seizure.", "Speech difficulty.", "Prior stroke."], excl={"normal", "infarct_acute"}, bg=True)

def infarct_acute():
    s = side(); terr = ch(["middle cerebral artery", "posterior cerebral artery", "anterior cerebral artery"])
    where = {"middle cerebral artery": ch(["insula and frontal operculum", "frontoparietal cortex and subcortical white matter", "basal ganglia and corona radiata"]),
             "posterior cerebral artery": "occipital pole and medial temporal lobe",
             "anterior cerebral artery": "medial frontal lobe and anterior cingulate gyrus"}[terr]
    return dict(f=[f"There is an area of restricted diffusion with corresponding T2/FLAIR hyperintensity in the {s} {terr} territory involving the {where}.",
                   ch(["There is mild local sulcal effacement without midline shift or hemorrhagic transformation.", "There is no hemorrhagic transformation or midline shift."])],
                i=[f"Acute {s} {terr.split()[0].upper() if False else terr} territory infarct without hemorrhage or significant mass effect."],
                h=[f"Sudden onset of {opp(s)}-sided weakness.", "Aphasia.", "Acute neurologic deficit.", "Facial droop and slurred speech.", "Stroke alert."],
                excl={"normal", "svd_none"}, bg=False)

def lacunes():
    n = ch(["few", "several", "multiple"])
    return dict(f=[f"There are {n} chronic lacunar infarcts in the " + ch(["bilateral basal ganglia and thalami", "left basal ganglia and right pons", "right corona radiata and bilateral thalami"]) + "."],
                i=["Chronic lacunar infarcts."], h=["Cognitive decline.", "Gait disturbance.", "Dizziness."], excl={"normal"}, bg=True)

def atrophy():
    deg = ch(["mild", "moderate", "marked"])
    med = ch([True, False])
    f = [f"There is {deg} generalized cerebral volume loss with prominence of the sulci and ventricles " + ch(["more than one would expect for a patient of this age group.", "appropriate to the degree of parenchymal loss."])]
    i = [f"{deg.capitalize()} generalized volume loss."]
    if med:
        f.append("There is disproportionate atrophy of the hippocampi and medial temporal lobes bilaterally.")
        i = [f"{deg.capitalize()} generalized volume loss with disproportionate medial temporal atrophy; correlate clinically for a neurodegenerative process."]
    return dict(f=f, i=i, h=["Memory loss.", "Cognitive decline.", "Dementia work-up.", "Confusion.", "Behavioral change."], excl={"normal", "nph"}, bg=True)

def svd():
    deg = ch(["mild", "moderate", "advanced"])
    form = ch(["few focal defects", "scattered punctate foci of T2/FLAIR hyperintensity", "patchy T2/FLAIR hyperintensity"]) if deg != "advanced" else "confluent T2/FLAIR hyperintensity"
    loc = ch(["periventricular white matter bilaterally", "periventricular and subcortical white matter", "deep and periventricular white matter"])
    return dict(f=[f"There are {form} in the {loc}, " + ch(["likely due to superimposed small vessel ischemic change rather than a demyelinating condition.",
                                                              "consistent with chronic small vessel ischemic change."]) if deg != "advanced"
                   else f"There is {form} throughout the {loc}, consistent with advanced chronic small vessel ischemic disease."],
                i=[f"{deg.capitalize()} chronic small vessel ischemic change."], h=["Headaches.", "Dizziness.", "Memory loss.", "Hypertension, dizziness.", "Transient visual loss."],
                excl={"normal", "ms"}, bg=True)

def ms():
    n = ch(["Multiple", "Numerous"]); act = R.random() < 0.5
    f = [f"{n} ovoid foci of T2/FLAIR hyperintensity are seen in the periventricular white matter, many oriented perpendicular to the lateral ventricles.",
         f"Additional lesions are present in the juxtacortical white matter of the {side()} {lobe()} lobe and in the {side()} " + ch(["middle cerebellar peduncle", "pons", "cervicomedullary junction"]) + "."]
    i = ["Multiple white matter lesions with a distribution characteristic of a demyelinating process such as multiple sclerosis."]
    if act:
        k = ch(["Two", "Three", "A single"])
        f.append(f"{k} lesion{'s' if k != 'A single' else ''} demonstrate{'' if k != 'A single' else 's'} enhancement following contrast administration; the remainder do not enhance.")
        i.append("Enhancing lesion(s), suggesting active demyelination.")
    else:
        f.append("None of the lesions demonstrate abnormal enhancement or restricted diffusion.")
    return dict(f=f, i=i, h=["Numbness and tingling; rule out demyelinating disease.", "Optic neuritis.", "Paresthesias.", "Relapsing neurologic symptoms."],
                contrast=True, excl={"normal", "svd"}, bg=True)

def mts():
    s = side()
    return dict(f=[f"There is increased T2/FLAIR signal with mild volume loss involving the {s} hippocampus, consistent with mesial temporal sclerosis.",
                   f"The {opp(s)} hippocampus is normal in size and signal. There is no cortical dysplasia or heterotopia identified."],
                i=[f"{s.capitalize()} mesial temporal sclerosis, which may represent the substrate for the patient's seizures."],
                h=["Seizures.", "Temporal lobe epilepsy.", "New-onset seizure."], excl={"normal"}, bg=True)

def sdh():
    s = side(); t = mm(3, 14); age = ch(["acute", "subacute", "chronic"])
    sig = {"acute": "acute blood products", "subacute": "subacute blood products", "chronic": "chronic blood products"}[age]
    return dict(f=[f"There is a thin extra-axial crescentic collection over the {s} frontoparietal convexity measuring up to {t} mm, with signal characteristics of {sig}.",
                   ch(["There is minimal mass effect on the underlying sulci without midline shift.", f"There is {mm(1,5)} mm of midline shift to the {opp(s)}."]),
                   "No parenchymal contusion or diffuse axonal injury is identified on susceptibility-weighted images."],
                i=[f"{s.capitalize()} frontoparietal subdural hematoma, {age} in appearance, measuring up to {t} mm."],
                h=["Head trauma, fall.", "Head injury.", "Altered mental status after fall."], excl={"normal"}, bg=False)

def meningioma():
    s = side(); loc = ch(["planum sphenoidale", f"{s} frontal convexity", f"{s} parasagittal region", f"{s} sphenoid wing", "falx cerebri"])
    a, b = size(1.0, 4.5), size(0.8, 3.5)
    return dict(f=[f"There is a well-circumscribed, extra-axial, dural-based mass along the {loc} measuring approximately {a} x {b} cm that enhances homogeneously.",
                   "A dural tail is present. There is no definite parenchymal invasion." if R.random() < .7 else "There is mild adjacent vasogenic edema."],
                i=[f"Enhancing extra-axial mass along the {loc}, most consistent with meningioma."],
                h=["Visual disturbance.", "Headaches.", "Seizure.", "Incidental finding on CT."], contrast=True, excl={"normal"}, bg=True)

def cavernoma():
    s = side(); l = lobe(); sz = size(0.5, 2.5)
    return dict(f=[f"A {sz} cm popcorn-appearing lesion with a complete hemosiderin rim is seen in the {s} {l} subcortical white matter, with blooming on susceptibility-weighted images.",
                   "There is no surrounding edema, new hemorrhage, or mass effect." + (" A small associated developmental venous anomaly is noted." if R.random() < .4 else "")],
                i=[f"{s.capitalize()} {l} cavernous malformation without acute hemorrhage."], h=["Follow-up of known cavernous malformation.", "Seizure.", "Headaches."], excl={"normal"}, bg=True)

def chiari():
    d = mm(5, 14)
    return dict(f=[f"The cerebellar tonsils extend approximately {d} mm below the level of the foramen magnum" + (" and appear peg-like." if d >= 8 else "."),
                   "The fourth ventricle is normal in position. There is no hydrocephalus or syrinx within the visualized upper cervical cord." if R.random() < .75 else "There is a small cervical syrinx within the visualized upper cord."],
                i=[f"Cerebellar tonsils {d} mm below the foramen magnum, " + ("consistent with Chiari I malformation." if d >= 5 and d >= 10 else "borderline to mild tonsillar ectopia.")],
                h=["Chronic headaches, evaluate for Chiari malformation.", "Occipital headaches.", "Neck pain and headache."], excl={"normal"}, bg=True)

def nph():
    return dict(f=["There is marked ventriculomegaly out of proportion to the degree of sulcal enlargement.",
                   "The callosal angle is narrowed. There is increased T2/FLAIR signal about the frontal horns consistent with transependymal CSF flow.",
                   "A prominent flow void is seen within the cerebral aqueduct. There is no obstructing mass."],
                i=["Ventriculomegaly disproportionate to sulcal enlargement; findings are suggestive of normal pressure hydrocephalus in the appropriate clinical setting."],
                h=["Gait disturbance and urinary incontinence.", "Gait difficulty and memory loss."], excl={"normal", "atrophy"}, bg=True)

def metastases():
    n = ch(["Two", "Three", "Four", "Multiple"])
    return dict(f=[f"{n} enhancing lesions are seen at the gray-white junction, the largest in the {side()} {lobe()} lobe measuring {size(0.8,2.8)} cm, with surrounding vasogenic edema.",
                   "There is mild local mass effect without midline shift."],
                i=[f"{n} enhancing supratentorial lesions with vasogenic edema, most concerning for metastatic disease in a patient with known malignancy."],
                h=["Known lung cancer, new headaches.", "Breast cancer, staging.", "Melanoma, neurologic symptoms."], contrast=True, excl={"normal", "svd_none"}, bg=False)

def pituitary():
    a = mm(4, 9)
    return dict(f=[f"There is a {a} mm hypoenhancing focus within the {side()} aspect of the anterior pituitary gland. The infundibulum is midline. The optic chiasm is normal in position."],
                i=[f"{a} mm focus in the pituitary gland, likely a microadenoma; correlate with endocrine evaluation."],
                h=["Amenorrhea, elevated prolactin.", "Hyperprolactinemia.", "Visual field defect."], contrast=True, excl={"normal"}, bg=True)

PRIMARY = dict(normal=normal, infarct_old=infarct_old, infarct_acute=infarct_acute, lacunes=lacunes, atrophy=atrophy, svd=svd, ms=ms,
               mts=mts, sdh=sdh, meningioma=meningioma, cavernoma=cavernoma, chiari=chiari, nph=nph, metastases=metastases, pituitary=pituitary)
DEFAULT_W = dict(normal=3, infarct_old=2, infarct_acute=2, lacunes=1, atrophy=2, svd=3, ms=1.5, mts=1, sdh=1, meningioma=1.5,
                 cavernoma=1, chiari=1, nph=1, metastases=1, pituitary=1)

# ---- incidental / secondary findings ----
def inc_sinus(): return dict(f=[f"There is mucosal thickening in the {ch(['left maxillary','right maxillary','bilateral ethmoid','sphenoid'])} sinus."], i=["Mild paranasal sinus disease."], bgkill={"sin"})
def inc_pineal(): return dict(f=[f"There is a {mm(5,12)} mm non-enhancing pineal cyst without mass effect on the tectum."], i=["Small pineal cyst, likely incidental."])
def inc_sella(): return dict(f=["The sella is partially empty with flattening of the pituitary gland along the sellar floor."], i=["Partially empty sella."])
def inc_mastoid(): return dict(f=[f"There is mild opacification of the {side()} mastoid air cells."], i=["Mild mastoid effusion."], bgkill={"sin"})
def inc_arach(): return dict(f=[f"There is a {mm(15,35)} mm arachnoid cyst in the {side()} middle cranial fossa without mass effect."], i=["Arachnoid cyst, likely incidental."])
def inc_dva(): return dict(f=["A small developmental venous anomaly is noted in the " + ch(["right cerebellar hemisphere", "left frontal lobe", "right frontal lobe"]) + "."], i=["Developmental venous anomaly, incidental."])
def inc_cavum(): return dict(f=["A cavum septum pellucidum is present, a normal variant."], i=[])
def inc_nodule(): return dict(f=[f"There is a {mm(5,15)} mm well-circumscribed subcutaneous nodule overlying the {side()} frontal scalp, most likely a sebaceous cyst."], i=["Scalp soft tissue nodule, likely benign."])
INCID = [inc_sinus, inc_pineal, inc_sella, inc_mastoid, inc_arach, inc_dva, inc_cavum, inc_nodule]

def build(weights):
    name = R.choices(list(weights), weights=list(weights.values()))[0]
    P = PRIMARY[name]()
    secondary = []
    parts = [P]
    # optional chronic companion changes
    if "all" not in P["excl"]:
        if name not in ("svd", "ms", "atrophy", "lacunes", "nph") and R.random() < .35 and "svd" not in P["excl"]:
            parts.append(svd()); secondary.append("svd")
        if name not in ("atrophy", "nph", "normal") and R.random() < .2:
            parts.append(atrophy()); secondary.append("atrophy")
    n_inc = R.choices([0, 1, 2], [.55, .35, .1])[0]
    killed = set()
    for fn in R.sample(INCID, n_inc):
        if name == "normal": break  # keep normal studies truly normal
        x = fn(); parts.append(x); secondary.append(fn.__name__[4:]); killed |= x.get("bgkill", set())
    contrast = any(p.get("contrast") for p in parts)
    seq = ch(SEQ_CONTRAST if contrast else SEQ)
    hist = ch(P["h"])
    findings = []
    for p in parts: findings += [x for x in p["f"] if x]
    # background sentences
    bg = []
    if P.get("bg", True) and not (name == "infarct_acute") or name == "normal":
        bg.append(ch(BG_BS)) if R.random() < .6 else None
        if "sin" not in killed: bg.append(ch(BG_SIN)) if R.random() < .6 else None
        bg.append(ch(BG_ORB)) if R.random() < .6 else None
        if R.random() < .4: bg.append(ch(BG_VESS))
    if name in ("infarct_acute", "sdh", "metastases") and R.random() < .5 and "sin" not in killed:
        bg.append(ch(BG_SIN))
    findings += [b for b in bg if b]
    prior = ch(PRIOR_NONE)
    findings.append(prior)
    imp = []
    for p in parts: imp += p["i"]
    imp.append(prior + ADDENDUM)
    imp_txt = " ".join(f"{k}. {t}" for k, t in enumerate(imp, 1)) if len(imp) > 2 or name != "normal" else " ".join(imp)
    if name == "normal":
        imp_txt = " ".join(f"{k}. {t}" for k, t in enumerate(imp, 1))
    txt = f"HISTORY: {hist} SEQUENCES: {seq} {' '.join(findings)} IMPRESSION: {imp_txt}\n"
    return txt, name, secondary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=50); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outdir", default="reports")
    ap.add_argument("--weights", default="", help="override, e.g. normal=5,ms=0")
    a = ap.parse_args()
    R.seed(a.seed)
    w = dict(DEFAULT_W)
    for kv in filter(None, a.weights.split(",")):
        k, v = kv.split("="); w[k] = float(v)
    w = {k: v for k, v in w.items() if v > 0}
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "labels.csv"), "w", newline="") as fh:
        cw = csv.writer(fh); cw.writerow(["file", "primary", "secondary"])
        for k in range(1, a.n + 1):
            txt, name, sec = build(w)
            fn = f"report_{k:04d}.txt"
            open(os.path.join(a.outdir, fn), "w").write(txt)
            cw.writerow([fn, name, ";".join(sec)])
    print(f"Wrote {a.n} reports to {a.outdir}/")

if __name__ == "__main__":
    main()
