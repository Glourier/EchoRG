"""Claims of an echocardiography report: extraction with an LLM judge, and the matching shared by RRF and FRC.

Run this file to extract the claims of the generated and reference reports of a run folder:

    python eval_reports/claims.py --run_dir <dir> --judge Qwen/Qwen3.8-27B

Then score them with rrf.py (generated report against reference report) or frc.py (generated report against the
findings given to the report writer).
"""
import os
import re
import json
import argparse

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources")
OUT_ROOT = os.path.join(os.environ.get("ECHORG_ROOT", "."), "outputs")
QUESTION_SECTION = {'IVC / SVC / Misc.': 'IVC / SVC / Miscellaneous'}
REPORT_SECTIONS = list(json.load(open(os.path.join(RES, "section_mapping.json"))).values())

SYSTEM = ("You extract atomic clinical claims from one section of an echocardiography report. Split the text into "
          "the smallest statements that can be true or false on their own (one finding or one measurement each). Map "
          "each claim to the id of the matching finding in the candidate list, or to \"other\" if none matches. "
          "polarity: \"present\" if the finding is stated, \"absent\" if it is explicitly negated (e.g. \"no "
          "pericardial effusion\"), \"uncertain\" if hedged (e.g. \"probably\", \"cannot exclude\", \"not well "
          "seen\"). value: the number for a measurement claim, otherwise null. Answer only with the JSON object.")


# ----------------------------------------------------------------------------- taxonomy

def load_taxonomy():
    q = pd.read_csv(os.path.join(RES, "findings.csv"))
    if 'in_report' in q.columns:      # the file lists all 604 findings of the model; the metrics use the 599 that
        q = q[q.in_report == 1].reset_index(drop=True)    # a report can state (not sex, age, heart rate, pressures)
    q['section'] = q.section.replace(QUESTION_SECTION)
    return q


def load_constraints():
    return json.load(open(os.path.join(RES, "finding_implications.json")))


# clinical priority of each finding, assigned by a senior cardiologist (1 high, 2 medium, 3 low, 4 not prioritized)
PRIORITY_WEIGHT = {1: 3.0, 2: 2.0, 3: 1.0, 4: 0.0}


def priority_weights():
    pr = pd.read_csv(os.path.join(RES, "finding_priority.csv"))
    return {t: PRIORITY_WEIGHT.get(p, 1.0) for t, p in zip(pr.task_name, pr.clinician_priority)}


# ----------------------------------------------------------------------------- report parsing

# EchoPrime report headings -> our sections; ECHOPRIME_FULL_LIST headings get the full candidate list (their findings
# sit in several sections: PASP under Tricuspid Valve, PA catheter under Pulmonic Valve, pulmonary vein flow ...)
ECHOPRIME_SECTIONS = {'Resting Segmental Wall Motion Analysis': 'Left Ventricle', 'Atrial Septum': 'Interatrial Septum',
                      'IVC': 'IVC / SVC / Miscellaneous'}
ECHOPRIME_FULL_LIST = {'Pulmonary Artery', 'Pulmonary Veins'}


def parse_report(text):
    """Report text -> {section: text}. JSON (optionally in a ```json fence) keyed by section names; otherwise
    'HEADING: text' lines; otherwise the whole text as one 'All' section."""
    s = text.strip()
    m = re.search(r'\{.*\}', s, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                return {str(k): v if isinstance(v, str) else json.dumps(v) for k, v in d.items() if v}
        except json.JSONDecodeError:
            pass
    alias, heads = {}, set(REPORT_SECTIONS)
    if '[SEP]' in s:      # EchoPrime: one line of "Heading: text [SEP]Heading: text ..." with its own headings
        s = s.replace('[SEP]', '\n')
        alias, heads = ECHOPRIME_SECTIONS, heads | set(ECHOPRIME_SECTIONS) | ECHOPRIME_FULL_LIST
    out, cur = {}, None
    for line in s.splitlines():
        h = re.match(r'^\s*\**\s*([A-Za-z /.]+?)\s*\**\s*:\s*(.*)$', line)
        if h and h.group(1).strip() in heads:
            cur = alias.get(h.group(1).strip(), h.group(1).strip())
            out[cur] = (out[cur] + " " + h.group(2)) if cur in out else h.group(2)
        elif cur:
            out[cur] += " " + line.strip()
    return out or {'All': s}


# ----------------------------------------------------------------------------- run folders and outputs

def judge_dir(judge):
    return os.path.join(OUT_ROOT, judge.split('/')[-1])


def run_name(args):
    return args.name or os.path.basename(os.path.normpath(args.run_dir))


def study_ids(args):
    return open(os.path.join(args.run_dir, 'study_ids.txt')).read().split()[:args.max_studies or None]


def add_run_args(p):
    p.add_argument('--run_dir', required=True, help='folder with study_ids.txt, reports_generated/, reports_gt/')
    p.add_argument('--name', default=None, help='run name in the outputs (default: basename of run_dir)')
    p.add_argument('--judge', default='Qwen/Qwen3.8-27B')
    p.add_argument('--max_studies', type=int, default=0)
    return p


# ----------------------------------------------------------------------------- extraction

def candidates_text(qs):
    return "\n".join(f"{r.task}: {r.phrase}" + (f" [{r.unit}]" if isinstance(r.unit, str) else '')
                     for r in qs.itertuples())


def schema_for(ids):
    return {'type': 'object', 'properties': {'claims': {'type': 'array', 'items': {
        'type': 'object', 'properties': {
            'text': {'type': 'string'}, 'finding': {'type': 'string', 'enum': ids + ['other']},
            'polarity': {'type': 'string', 'enum': ['present', 'absent', 'uncertain']},
            'value': {'type': ['number', 'null']}},
        'required': ['text', 'finding', 'polarity', 'value']}}}, 'required': ['claims']}


def extract(args):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    q = load_taxonomy()
    jobs = []        # (cache path, section, text)
    for role, sub, prefix in [('_reference', 'reports_gt', 'gt_report_'),
                              (run_name(args), 'reports_generated', 'generated_report_')]:
        if role == '_reference' and args.skip_reference:
            continue
        cdir = os.path.join(judge_dir(args.judge), 'claims', role)
        os.makedirs(cdir, exist_ok=True)
        for sid in study_ids(args):
            path = f"{cdir}/{sid}.json"
            f = os.path.join(args.run_dir, sub, f"{prefix}{sid}.txt")
            if os.path.exists(path) or not os.path.exists(f):
                continue
            for sec, text in parse_report(open(f).read()).items():
                if isinstance(text, str) and text.strip():
                    jobs.append((path, sec, text.strip()))
    print(f"{len(jobs)} report sections to extract with {args.judge}", flush=True)
    if not jobs:
        return
    llm = LLM(model=args.judge, max_model_len=16384, gpu_memory_utilization=0.9, tensor_parallel_size=args.tp,
              enable_prefix_caching=True, trust_remote_code=True,
              **({'limit_mm_per_prompt': {'image': 0, 'video': 0}} if 'qwen' in args.judge.lower() else {}))
    convs, sps = [], []
    for _, sec, text in jobs:
        qs = q[q.section.isin([sec, 'Global'])] if sec in REPORT_SECTIONS else q
        convs.append([{'role': 'system', 'content': SYSTEM},
                      {'role': 'user', 'content': f"Section: {sec}\n\nCandidate findings (id: description [unit]):\n"
                                                  f"{candidates_text(qs)}\n\nSection text:\n{text}"}])
        sps.append(SamplingParams(temperature=0.0, seed=0, max_tokens=4096,
                                  structured_outputs=StructuredOutputsParams(json=schema_for(qs.task.tolist()))))
    kw = {'chat_template_kwargs': {'enable_thinking': False}} if 'qwen' in args.judge.lower() else {}
    outs = llm.chat(convs, sps, **kw)
    per_file = {}
    for (path, sec, _), o in zip(jobs, outs):
        try:
            claims = json.loads(o.outputs[0].text)['claims']
        except (json.JSONDecodeError, KeyError):
            claims = [{'error': o.outputs[0].text[:500]}]
        per_file.setdefault(path, []).extend({**c, 'section': sec} for c in claims)
    for path, claims in per_file.items():
        json.dump(claims, open(path, 'w'), indent=1)
    print(f"wrote {len(per_file)} claim files", flush=True)


# ----------------------------------------------------------------------------- matching

def tolerance(r, unit):
    """Value agreement: within 10% of the reference, at least 5 points for percentages (EF) and mmHg."""
    tol = 0.1 * abs(r)
    if unit in ('%', 'mmHg'):
        tol = max(tol, 5.0)
    return tol


def closure_edges(constraints):
    """Implications + membership edges member -> v: group (recursively through nested groups), so implications that
    start at a virtual node fire: mild_AS -> v:AS_grade -> AS."""
    member = [(m, v) for v, ms in constraints['virtual_nodes'].items() for m in ms if v.startswith('v:')]   # not ROOT
    return [tuple(e) for e in constraints['implications']] + member


def closure(claims, edges):
    """Upward closure on the implications (child present => parent present), so that "critical AS" also states "AS".
    v: groups are expanded through closure_edges; v: nodes themselves are never emitted as claims."""
    present = {c['finding'] for c in claims if c.get('polarity') == 'present'}
    add, changed = set(), True
    while changed:
        changed = False
        for a, b in edges:
            if a in present | add and b not in present | add:
                add.add(b)
                changed = True
    return claims + [{'finding': b, 'polarity': 'present', 'value': None, 'implied': True} for b in sorted(add)
                     if not b.startswith('v:')]


# ids for one quantity are merged into the id the judge uses for most reference claims
ALIAS = {'EstimatedLVEjectionFra': 'LVEjectionFraction', 'LVEjectionFractionMOD': 'LVEjectionFraction',
         'RightAtrialPressure': 'RAP_from_text'}

# Severity of a graded finding. Grade words are matched as whole "_"-separated tokens of the finding id (so "trace"
# does not match "tracheal"), the two-word grades first. Adverb forms (mildly ...) and the taxonomy's abbreviations
# (mod / sev, e.g. TV_mod_red_mobility_anterior) count as the word they shorten.
SEV_PHRASES = [(('moderate', 'to', 'severe'), 2.5), (('moderately', 'to', 'severely'), 2.5), (('mod', 'to', 'sev'), 2.5),
               (('mild', 'to', 'moderate'), 1.5), (('mildly', 'to', 'moderately'), 1.5), (('mild', 'to', 'mod'), 1.5)]
SEV_WORDS = {**dict.fromkeys(['trace', 'trivial', 'minimal', 'physiologic'], 0.5),
             **dict.fromkeys(['mild', 'mildly', 'small'], 1.0),
             **dict.fromkeys(['moderate', 'moderately', 'medium', 'mod'], 2.0),
             **dict.fromkeys(['severe', 'severely', 'large', 'critical', 'massive', 'torrential', 'sev'], 3.0)}


def severity_word(f):
    """(severity, matched word) from the grade word of a finding id; (None, None) if it has none."""
    tok = f.lower().split('_')
    for ph, s in SEV_PHRASES:
        if any(tuple(tok[i:i + len(ph)]) == ph for i in range(len(tok) - len(ph) + 1)):
            return s, '_'.join(ph)
    for w in tok:
        if w in SEV_WORDS:
            return SEV_WORDS[w], w
    return None, None


def canonical(claims):
    """Merge the ids of one quantity, and map the double negative "no_AS absent" to "no_AS present" (the judge
    writes "no aortic stenosis" either way)."""
    claims = [{**c, 'finding': ALIAS[c['finding']]} if c.get('finding') in ALIAS else c for c in claims]
    return [{**c, 'polarity': 'present'} if str(c.get('finding', '')).startswith('no_') and c.get('polarity') == 'absent'
            else c for c in claims]


class Matcher:
    """Deterministic matching of the claims of a generated report against target claims (the reference report for
    RRF, the writer input for FRC). Each claim is weighted by the clinical priority of its finding and, for a stated
    graded finding, by the severity of its grade."""

    def __init__(self, q, constraints):
        self.edges = closure_edges(constraints)
        self.unit = dict(zip(q.task, q.unit))
        pw = priority_weights()
        self.weight = {t: pw.get(t, 1.0) for t in q.task}
        virtual = constraints['virtual_nodes']

        def leaves(n):
            return [x for c in virtual[n] for x in leaves(c)] if n in virtual else [n]
        self.group_of = {}            # finding -> list of sibling-leaf sets it belongs to
        for _, members in list(constraints['exclusive_groups'].items()) + list(constraints['ordinal_groups'].items()):
            sets = [set(leaves(m)) for m in members]
            for i, s in enumerate(sets):
                others = set().union(*[o for j, o in enumerate(sets) if j != i]) - s
                for f in s:
                    self.group_of.setdefault(f, []).append(others)
        self.rungs = {}               # leaf of an ordinal group -> [(group, rung index)]
        for gid, members in constraints['ordinal_groups'].items():
            for i, mbr in enumerate(members):
                for f in leaves(mbr):
                    self.rungs.setdefault(f, []).append((gid, i))
        self.severity = {f: (severity_word(f)[0] or 1.0) for f in self.rungs}

    def wt(self, f, polarity):
        """Claim weight: the priority weight, times the grade severity of a stated (present) graded finding."""
        w = self.weight.get(f, 1.0)
        if polarity == 'present' and not f.startswith('no_'):
            w *= self.severity.get(f, 1.0)
        return w

    def adjacent(self, f, gen):
        """A generated present claim one rung away from f on one of f's ordinal ladders."""
        for gid, i in self.rungs.get(f, []):
            for g, c in gen.items():
                if c['polarity'] == 'present' and any(h == gid and abs(j - i) == 1 for h, j in self.rungs.get(g, [])):
                    return True
        return False

    @staticmethod
    def index(claims):
        """finding -> claim (first 'present' claim wins over absent / uncertain for the same finding)."""
        d = {}
        for c in claims:
            f = c.get('finding')
            if not f or f == 'other' or 'error' in c:
                continue
            if f not in d or (c['polarity'] == 'present' and d[f]['polarity'] != 'present'):
                d[f] = c
        return d

    def conflicts(self, f, ref):
        """Target findings that are mutually exclusive with f and stated present."""
        out = set()
        for others in self.group_of.get(f, []):
            out |= {g for g in others if g in ref and ref[g]['polarity'] == 'present'}
        return out

    def score(self, gen_claims, ref_claims):
        """Rows for precision (side 'gen', one per generated claim) and recall (side 'ref', one per target claim)."""
        gen = self.index(closure(canonical(gen_claims), self.edges))
        ref = self.index(closure(canonical(ref_claims), self.edges))
        rows = []
        for f, c in gen.items():
            if c['polarity'] == 'uncertain':
                cat = 'hedged'
            elif f in ref and ref[f]['polarity'] != c['polarity'] and ref[f]['polarity'] != 'uncertain':
                cat = 'contradiction'
            elif f in ref and c['polarity'] == 'present':
                r, g = ref[f].get('value'), c.get('value')
                cat = 'wrong_value' if (r is not None and g is not None
                                        and abs(g - r) > tolerance(r, self.unit.get(f))) else 'supported'
            elif f in ref:
                cat = 'supported'
            elif c['polarity'] == 'present' and self.conflicts(f, ref):
                cat = 'wrong_grade'
            elif c['polarity'] == 'absent':
                cat = 'unverifiable_negative'       # negation of something the target does not mention
            else:
                cat = 'unsupported'
            rows.append({'side': 'gen', 'finding': f, 'category': cat, 'weight': self.wt(f, c['polarity'])})
        for f, c in ref.items():      # grade-aware recall: 1 supported, 0.5 adjacent grade, 0 otherwise
            if c['polarity'] == 'uncertain':
                continue
            g = gen.get(f)
            r, v = c.get('value'), (g or {}).get('value')
            if g is not None and g['polarity'] == c['polarity'] and not (
                    r is not None and v is not None and abs(v - r) > tolerance(r, self.unit.get(f))):
                cat, cr = 'covered', 1.0
            elif c['polarity'] == 'present' and self.adjacent(f, gen):
                cat, cr = 'adjacent', 0.5
            else:
                cat, cr = ('not_credited' if g is not None else 'omitted'), 0.0
            rows.append({'side': 'ref', 'finding': f, 'category': cat, 'credit': cr, 'weight': self.wt(f, c['polarity'])})
        return rows


SCORED = ['supported', 'contradiction', 'wrong_value', 'wrong_grade', 'unsupported']


def summarise(df):
    """Precision, recall and F1 (weighted and unweighted), error rates over the generated claims, omission rate."""
    g, r = df[(df.side == 'gen') & df.category.isin(SCORED)], df[df.side == 'ref']
    out = {}
    for name, w in [('weighted', 'weight'), ('unweighted', None)]:
        gw = g[w] if w else pd.Series(1.0, index=g.index)
        rw = r[w] if w else pd.Series(1.0, index=r.index)
        p = gw[g.category == 'supported'].sum() / max(gw.sum(), 1e-9)
        rc = (rw * r.credit).sum() / max(rw.sum(), 1e-9)
        out[f'{name}_precision'], out[f'{name}_recall'] = p, rc
        out[f'{name}_f1'] = 2 * p * rc / max(p + rc, 1e-9)
    n_gen = max(len(g), 1)
    out.update({f'rate_{c}': (g.category == c).sum() / n_gen for c in SCORED[1:]})
    out['omission_rate'] = (r.category == 'omitted').mean() if len(r) else float('nan')
    return out


if __name__ == "__main__":
    p = add_run_args(argparse.ArgumentParser(description="Extract the claims of generated and reference reports."))
    p.add_argument('--tp', type=int, default=1, help='number of GPUs for the judge')
    p.add_argument('--skip_reference', action='store_true', help='extract the generated reports only')
    extract(p.parse_args())
