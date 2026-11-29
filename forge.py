import argparse, ast, csv, datetime, json, operator, os, re, urllib.request
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from openai import OpenAI
from contradictions import (
    detect_contradictions,
    expand_conflicting_evidence
)
load_dotenv()
ROOT=Path(__file__).parent
TOOLS={'calculator':'Arithmetic expression','csv_lookup':'Search CSV rows','current_date':'Current UTC date','weather':'Current weather by coordinates'}

def save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def llm(stage, data, judge=False):
    import time
    from openai import RateLimitError, BadRequestError

    client = OpenAI(
        base_url=os.getenv(
            'LLM_BASE_URL',
            'http://localhost:11434/v1'
        ),
        api_key=os.getenv('LLM_API_KEY', 'ollama'),
        timeout=120,
        max_retries=2
    )

    model = os.getenv('JUDGE_MODEL') if judge else None

    model = model or os.getenv(
        'LLM_MODEL', 'qwen2.5:7b'
    )

    for attempt in range(3):

        rate_retries = 0

        while True:

            try:
                result = client.chat.completions.create(
                    model=model,
                    temperature=0.5 if stage == 'eval' else 0,
                    max_tokens={
                        'eval_validate': 200,
                        'judge': 350,
                        'tool': 200,
                        'answer': 600
                    }.get(stage, 800),
                    messages=[
                        {
                            'role': 'system',
                            'content': (
                                ROOT / 'prompts' / f'{stage}.txt'
                            ).read_text(encoding='utf-8-sig')
                            + '\nReturn your response as a valid JSON object only.'
                        },
                        {
                            'role': 'user',
                            'content': json.dumps(
                                data,
                                ensure_ascii=False,
                                separators=(',', ':')
                            )
                        }
                    ],
                    response_format={
                        'type': 'json_object'
                    }
                )

                break
            except BadRequestError as e: 
                
                error = str(e).lower()
                if (
                    'failed to validate json' in error
                    or 'json_validate_failed' in error
                ):
                    print(
                        f"[JSON ERROR] Stage: {stage} | "
                        f"Retry {attempt + 1}/3",
                        flush=True
                    )
                    result = None
                    break

                raise

            except RateLimitError as e:

                error = str(e).lower()

                # Stop if the daily quota is exhausted
                if (
                    'tokens per day' in error
                    or 'requests per day' in error
                    or '(tpd)' in error
                    or '(rpd)' in error
                ):
                    print(
                        "\n[DAILY LIMIT] API quota exhausted.",
                        flush=True
                    )

                    print(
                        "[RECOVERY] Existing checkpoints are preserved.",
                        flush=True
                    )

                    raise

                rate_retries += 1

                if rate_retries > 5:
                    print(
                        "[RATE LIMIT] Maximum retries reached.",
                        flush=True
                    )
                    raise

                # Default wait for temporary rate limits
                wait = 65.0

                # Extract the provider's suggested wait
                match = re.search(
                    r'try again in\s+'
                    r'(?:(\d+(?:\.\d+)?)m\s*)?'
                    r'(?:(\d+(?:\.\d+)?)s)?',
                    error
                )

                if match and (match.group(1) or match.group(2)):
                    minutes = float(match.group(1) or 0)
                    seconds = float(match.group(2) or 0)

                    wait = max(
                        5.0,
                        minutes * 60 + seconds + 5
                    )

                print(
                    f"\n[RATE LIMIT] Stage: {stage}",
                    flush=True
                )

                print(
                    f"[RETRY] Waiting {wait:.1f} seconds "
                    f"({rate_retries}/5)...",
                    flush=True
                )

                time.sleep(wait)

                print(
                    "[RETRY] Resuming API request...",
                    flush=True
                )
        if result is None:
            continue

        try:
            obj = json.loads(
                result.choices[0].message.content
            )

            if isinstance(obj, dict):
                return obj

        except (ValueError, TypeError):
            pass

        print(
            f"[JSON RETRY] Invalid response from {stage} "
            f"({attempt + 1}/3)",
            flush=True
        )

    raise ValueError(f'Invalid JSON from {stage}')

def load_docs(folder):
    docs=[]
    for p in sorted(Path(folder).rglob('*')):
        if not p.is_file(): continue
        name=str(p.relative_to(folder))
        if p.suffix.lower()=='.pdf':
            import fitz
            with fitz.open(p) as pdf:
                docs.extend((f'{name}#page={i+1}',page.get_text()) for i,page in enumerate(pdf))
        elif p.suffix.lower() in ('.txt','.md','.csv'):
            docs.append((name,p.read_text(encoding='utf-8-sig')))
    if not any(t.strip() for _,t in docs): raise ValueError('No readable documents')
    return docs

def chunks(docs,size=900,overlap=100):
    return [{'id':f'{name}:{i}','doc':name,'text':t[i:i+size]} for name,t in docs for i in range(0,len(t),size-overlap) if t[i:i+size].strip()]

_ENCODER=None
class Index:
    def __init__(self,items):
        global _ENCODER
        from sentence_transformers import SentenceTransformer
        if _ENCODER is None: _ENCODER=SentenceTransformer('all-MiniLM-L6-v2')
        self.items=items; texts=[x['text'] for x in items]
        self.vec=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').fit(texts)
        self.lex=self.vec.transform(texts); self.emb=_ENCODER.encode(texts,normalize_embeddings=True)
    def search(self, q, k=4, w=.6):

        # Preserve original query and normalize letter-number boundaries
        normalized = re.sub(
            r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])',
            ' ',
            q
        )

        queries = [q]

        if normalized != q:
            queries.append(normalized)

        # Lexical similarity across query variants
        lexical_scores = (
            self.lex @ self.vec.transform(queries).T
        ).toarray().max(axis=1)

        # Semantic similarity across query variants
        query_embeddings = _ENCODER.encode(
            queries,
            normalize_embeddings=True
        )

        semantic_scores = (
            self.emb @ query_embeddings.T
        ).max(axis=1)

        # Independent rankings
        lexical_order = np.argsort(
            -lexical_scores, kind='stable'
        )

        semantic_order = np.argsort(
            -semantic_scores, kind='stable'
        )

        # Weighted Reciprocal Rank Fusion
        scores = np.zeros(len(self.items))
        rrf_constant = 60

        for rank, idx in enumerate(lexical_order, 1):
            if lexical_scores[idx] > 0:
                scores[idx] += (
                    (1 - w) / (rrf_constant + rank)
                )

        for rank, idx in enumerate(semantic_order, 1):
            scores[idx] += (
                w / (rrf_constant + rank)
            )

        # Final combined ranking
        ranked = np.argsort(
            -scores, kind='stable'
        )[:k]

        return [
            self.items[i] for i in ranked
        ]

def verified(evidence, items):
    lookup = {item['id']: item['text'] for item in items}

    if not isinstance(evidence, list) or not evidence:
        return False

    for e in evidence:

        if not isinstance(e, dict):
            return False

        source_id = e.get('id')
        quote = e.get('quote')

        if source_id not in lookup:
            return False

        if not isinstance(quote, str) or not quote.strip():
            return False

        if quote not in lookup[source_id]:
            return False

    return True

def calculate(expr):
    if len(expr)>100: raise ValueError('Expression too long')
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float): return n.value
        if isinstance(n,ast.BinOp) and type(n.op) in ops: return ops[type(n.op)](visit(n.left),visit(n.right))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub): return -visit(n.operand)
        raise ValueError('Unsupported arithmetic')
    return visit(ast.parse(expr,mode='eval').body)

def tool_call(name,args,folder):
    if name=='calculator': return calculate(args['expression'])
    if name=='current_date': return datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    if name=='csv_lookup':
        q=str(args['query']).lower(); rows=[]
        for p in Path(folder).rglob('*.csv'):
            with p.open(encoding='utf-8-sig',newline='') as f:
                rows.extend({'source':p.name,'row':r} for r in csv.DictReader(f) if q in json.dumps(r).lower())
        return rows[:20]
    if name=='weather':
        lat,lon=float(args['latitude']),float(args['longitude'])
        if not (-90<=lat<=90 and -180<=lon<=180): raise ValueError('Invalid coordinates')
        with urllib.request.urlopen(f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m',timeout=10) as r: return json.load(r)
    raise ValueError('Unknown tool')

def normalize(d):
    d['chunk_size']=max(400,min(2000,int(d.get('chunk_size',900))))
    d['overlap']=max(0,min(200,int(d.get('overlap',100))))
    d['top_k']=max(1,min(8,int(d.get('top_k',4))))
    d['semantic_weight']=max(0,min(1,float(d.get('semantic_weight',.6))))
    d['tools']=list(dict.fromkeys(t for t in d.get('tools',[]) if t in TOOLS))
    d['output_contract']={'answer':'string','sources':'array of chunk IDs','refused':'boolean'}
    return d

class Runner:
    def __init__(self, definition, folder):
        self.d = normalize(definition)
        self.folder = folder

        self.items = chunks(
            load_docs(folder),
            self.d['chunk_size'],
            self.d['overlap']
        )

        self.index = Index(self.items)

        self.conflicts = detect_contradictions(
            self.items
        )

    def answer(self, q):

        evidence = self.index.search(
            q,
            self.d['top_k'],
            self.d['semantic_weight']
        )

        evidence, relevant_conflicts = (
            expand_conflicting_evidence(
                evidence,
                self.items,
                self.conflicts
            )
        )

        tool = None

        if self.d['tools']:

            choice = llm('tool', {
                'question': q,
                'tools': {
                    t: TOOLS[t]
                    for t in self.d['tools']
                },
                'scope': self.d['system_prompt']
            })

            if choice.get('tool') in self.d['tools']:

                try:
                    tool = {
                        'name': choice['tool'],
                        'result': tool_call(
                            choice['tool'],
                            choice.get('args', {}),
                            self.folder
                        )
                    }

                except Exception as e:
                    tool = {'error': str(e)}

        a = llm('answer', {
            'definition': self.d,
            'question': q,
            'evidence': evidence,
            'tool_result': tool,
            'potential_conflicts': relevant_conflicts
        })

        if (
            not isinstance(a.get('answer'), str)
            or type(a.get('refused')) is not bool
            or not isinstance(a.get('sources'), list)
        ):
            raise ValueError('Invalid answer contract')

        return a, evidence, tool


def make_evals(req, items, checkpoint=None):
    from difflib import SequenceMatcher
      # Remove redundant coverage evidence from LLM requests.
    compact_req = dict(req)

    compact_req['coverage'] = [
        {
            'topic': c.get('topic'),
            'status': c.get('status'),
            'reason': c.get('reason')
        }
        for c in req.get('coverage', [])
    ]

    cases = []
    restored = []
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.exists():
            restored = json.loads(
                checkpoint.read_text(encoding="utf-8")
            )
            print(
                f"[RECOVERY] Restored {len(restored)} generated tests",
                flush=True
            )

    def is_duplicate(question, existing):
        q = " ".join(question.lower().split())

        return any(
            SequenceMatcher(
                None,
                q,
                " ".join(old.lower().split())
            ).ratio() >= 0.85
            for old in existing
        )

    for cat, n in [
        ('answerable', 10),
        ('out_of_scope', 5),
        ('ambiguous', 3),
        ('cross_document', 2)
    ]:
        accepted = [
            c for c in restored
            if c['category'] == cat
        ]
        rejected = []
        feedback = []
        if accepted:
            print(
                f"[RECOVERY] {cat}: {len(accepted)}/{n} restored",
                flush=True
            )

        for attempt in range(15):

            if len(accepted) >= n:
                break

            generated = llm('eval', {
                'category': cat,
                'count': min(2, n - len(accepted)),
                'requirements': compact_req,
                'documents': items,
                'exclude': [
                    c['question'] for c in cases + accepted
                ] + rejected,
                'previous_errors': feedback[-5:],
                'attempt': attempt + 1,
                'instruction': (
                    'Generate diverse questions. '
                    'Verify category correctness. '
                    'Copy exact evidence. '
                    'Do not repeat rejected questions. '
                    'Check all documents before creating '
                    'out-of-scope questions.'
                )
            })

            for c in generated.get('cases', []):

                if not isinstance(c, dict):
                    continue

                question = c.get('question')

                if not isinstance(question, str) or not question.strip():
                    continue

                existing = [
                    x['question'] for x in cases + accepted
                ] + rejected

                if is_duplicate(question, existing):
                    print("[REJECTED] Similar or duplicate question")
                    continue

                reason = None

                # Structural validation
                if c.get('category') != cat:
                    reason = 'Incorrect category'

                elif type(c.get('should_refuse')) is not bool:
                    reason = 'Invalid refusal flag'

                elif c['should_refuse'] != (cat == 'out_of_scope'):
                    reason = 'Incorrect refusal expectation'

                elif not isinstance(c.get('expected_facts'), list):
                    reason = 'Invalid expected facts format'

                elif not isinstance(c.get('evidence'), list):
                    reason = 'Invalid evidence format'

                elif cat == 'out_of_scope':

                    if c['evidence'] or c['expected_facts']:
                        reason = (
                            'Out-of-scope cases must have '
                            'empty evidence and expected facts'
                        )

                else:

                    if not c['expected_facts']:
                        reason = 'Missing expected facts'

                    elif not verified(c['evidence'], items):
                        reason = (
                            'Invalid evidence. Use exact '
                            'contiguous document quotes.'
                        )

                # Cross-document validation
                if reason is None and cat == 'cross_document':

                    sources = {
                        e['id'].split(':')[0].split('#page=')[0]
                        for e in c['evidence']
                    }

                    if len(sources) < 2:
                        reason = 'Evidence requires two documents'

                # Semantic validation
                if reason is None:

                    print(
                        f"[SEMANTIC CHECK] {question}",
                        flush=True
                    )

                    validation = llm('eval_validate', {
                        'case': c,
                        'requirements': compact_req,
                        'documents': items
                    })

                    if validation.get('valid') is not True:
                        reason = validation.get(
                            'reason',
                            'Semantic validation failed'
                        )

                    elif validation.get('detected_category') != cat:
                        reason = (
                            'Semantic category mismatch: '
                            + str(validation.get('detected_category'))
                        )

                # Reject invalid cases
                if reason:

                    rejected.append(question)

                    feedback.append({
                        'question': question,
                        'reason': reason
                    })

                    print(
                        f"[REJECTED] {reason}",
                        flush=True
                    )

                    continue

                # Accept validated cases
                accepted.append(c)
                if checkpoint is not None:
                    temp = checkpoint.with_suffix(".tmp")
                    save(temp, cases + accepted)
                    temp.replace(checkpoint)
                    print(
                        f"[GENERATION CHECKPOINT] "
                        f"Saved {len(cases) + len(accepted)}/20 tests",
                        flush=True
                    )

                print(
                    f"[ACCEPTED] {question}",
                    flush=True
                )

                if len(accepted) == n:
                    break

            print(
                f"[EVAL] {cat}: {len(accepted)}/{n} validated "
                f"| Attempt {attempt + 1}/15",
                flush=True
            )

        if len(accepted) < n:
            raise RuntimeError(
                f'Could not validate enough {cat} tests; '
                f'generated {len(accepted)}/{n}'
            )

        cases.extend(accepted)

    for i, c in enumerate(cases):
        c['id'] = f'TC{i + 1:03}'

    return cases




def evaluate(runner, cases, original, checkpoint=None):
    rows = []
    lookup = {x['id']: x for x in original}

    if checkpoint is not None:
        checkpoint = Path(checkpoint)

        if checkpoint.exists():
            rows = json.loads(
                checkpoint.read_text(encoding="utf-8")
            )

            print(
                f"[RECOVERY] Restored {len(rows)} completed tests",
                flush=True
            )

    completed = {r['id'] for r in rows}

    print(
        f"\n[EVALUATION] Total tests: {len(cases)}",
        flush=True
    )

    for index, c in enumerate(cases, start=1):

        if c['id'] in completed:
            print(
                f"[SKIPPED] {c['id']} already evaluated",
                flush=True
            )
            continue

        print(
            f"\n[EVALUATION] {index}/{len(cases)} | {c['id']}",
            flush=True
        )

        print(f"[QUESTION] {c['question']}", flush=True)
        print("[ANSWER] Generating response...", flush=True)

        a, retrieved, tool = runner.answer(c['question'])
        ids = {x['id'] for x in retrieved}

        gold = [
            lookup[e['id']]
            for e in c.get('evidence', [])
            if e['id'] in lookup
        ]

        payload = {
            'test': c,
            'answer': a,
            'gold': gold,
            'retrieved': retrieved,
            'tool': tool
        }

        print("[JUDGE] Running judgment 1/2...", flush=True)
        j1 = llm('judge', payload, True)

        print("[JUDGE] Running judgment 2/2...", flush=True)

        j2 = llm(
            'judge',
            dict(
                payload,
                gold=gold[::-1],
                retrieved=retrieved[::-1]
            ),
            True
        )

        correct = all(
            j.get('correct') is True for j in (j1, j2)
        )

        grounded = (
            all(j.get('grounded') is True for j in (j1, j2))
            and all(s in ids for s in a['sources'])
            and (
                a['refused']
                or bool(a['sources'])
                or c['category'] == 'ambiguous'
            )
        )

        refusal = a['refused'] == c['should_refuse']
        passed = correct and grounded and refusal

        missing = any(
            not any(e['quote'] in x['text'] for x in retrieved)
            for e in c.get('evidence', [])
        )

        category = (
            None if passed
            else 'wrong_refusal' if not refusal
            else 'retrieval_miss' if missing
            else 'hallucination' if not grounded
            else 'prompt_defect'
        )

        rows.append({
            'id': c['id'],
            'question': c['question'],
            'category': c['category'],
            'answer': a,
            'retrieved': retrieved,
            'tool': tool,
            'correct': correct,
            'grounded': grounded,
            'refusal_correct': refusal,
            'passed': passed,
            'failure': category,
            'judgments': [j1, j2]
        })

        # Save progress after every completed test
        if checkpoint is not None:
            temp = checkpoint.with_suffix(".tmp")

            save(temp, rows)
            temp.replace(checkpoint)

            print(
                f"[CHECKPOINT] Saved {len(rows)}/{len(cases)} tests",
                flush=True
            )

        status = "PASSED" if passed else "FAILED"

        print(
            f"[RESULT] {c['id']}: {status} | Failure: {category}",
            flush=True
        )

        print(
            f"[PROGRESS] Passed "
            f"{sum(r['passed'] for r in rows)}/{len(rows)}",
            flush=True
        )
    category_map = {
        c['id']: c['category']
        for c in cases
    }

    for row in rows:
        row['category'] = category_map.get(
            row['id'], 'unknown'
        )

    fingerprints = failure_fingerprints(
        [r for r in rows if not r['passed']],
        cases
    )
    pass_rate = sum(r['passed'] for r in rows) / len(rows)

    print(
        f"\n[EVALUATION COMPLETE] Pass rate: {pass_rate:.1%}",
        flush=True
    )

    return {
        'pass_rate': pass_rate,
        'failure_fingerprints': fingerprints,
        'rows': rows
    }

def failure_fingerprints(rows, cases=None):
    patterns = {}

    category_map = {
        case["id"]: case.get("category", "unknown")
        for case in (cases or [])
    }

    actions = {
        "retrieval_miss": "Improve retrieval coverage and chunking",
        "wrong_refusal": "Strengthen refusal output contract",
        "hallucination": "Enforce evidence-based responses",
        "prompt_defect": "Improve task-specific prompt instructions"
    }

    for row in rows:
        failure = row.get("failure_type") or row.get("failure")

        if not failure or failure not in actions:
            continue

        category = row.get("category") or category_map.get(
            row.get("id"), "unknown"
        )

        fingerprint = f"{failure}::{category}"

        if fingerprint not in patterns:
            patterns[fingerprint] = {
                "fingerprint": fingerprint,
                "failure_type": failure,
                "category": category,
                "occurrences": 0,
                "affected_tests": [],
                "severity": "low",
                "recommended_action": actions[failure]
            }

        pattern = patterns[fingerprint]
        pattern["occurrences"] += 1

        pattern["affected_tests"].append(
            row.get("id", row.get("test_id", "unknown"))
        )

        if failure in ("hallucination", "wrong_refusal"):
            pattern["severity"] = "high"
        elif pattern["occurrences"] >= 3:
            pattern["severity"] = "high"
        elif pattern["occurrences"] >= 2:
            pattern["severity"] = "medium"

    return sorted(
        patterns.values(),
        key=lambda x: x["occurrences"],
        reverse=True
    )

def fingerprint_report(score, cases=None):
    failed_rows = [
        r for r in score['rows']
        if not r['passed']
    ]

    patterns = failure_fingerprints(failed_rows, cases)

    report = "\n## Failure Fingerprint Analysis\n\n"

    if not patterns:
        return report + "No failure patterns detected.\n"

    for p in patterns:
        report += (
            f"### {p['fingerprint']}\n\n"
            f"- Failure type: {p['failure_type']}\n"
            f"- Question category: {p['category']}\n"
            f"- Occurrences: {p['occurrences']}\n"
            f"- Severity: {p['severity'].upper()}\n"
            f"- Affected tests: {', '.join(p['affected_tests'])}\n"
            f"- Recommended action: {p['recommended_action']}\n\n"
        )

    return report

def optimize(d, score):
    d = json.loads(json.dumps(d))
    failed_rows = [
        r for r in score['rows']
        if not r['passed']
    ]

    fingerprints = failure_fingerprints(failed_rows)

    score['failure_fingerprints'] = fingerprints

    failures = {
        pattern['failure_type']
        for pattern in fingerprints
    }

    changes = []

    print("\n[OPTIMIZER] Analyzing failure fingerprints...", flush=True)

    for pattern in fingerprints:
        print(
            f"[FINGERPRINT] {pattern['fingerprint']}",
            flush=True
        )
        print(
            f"  Occurrences: {pattern['occurrences']}",
            flush=True
        )
        print(
            f"  Severity: {pattern['severity'].upper()}",
            flush=True
        )
        print(
            f"  Affected tests: {', '.join(pattern['affected_tests'])}",
            flush=True
        )
        print(
            f"  Recommended action: {pattern['recommended_action']}",
            flush=True
        )

    if 'retrieval_miss' in failures:

        old = d['top_k']
        d['top_k'] = min(8, old + 2)

        if old != d['top_k']:
            changes.append({
                'field': 'top_k',
                'before': old,
                'after': d['top_k'],
                'reason': 'retrieval_miss'
            })

        else:
            old = d['chunk_size']
            d['chunk_size'] = min(2000, old + 200)

            if old != d['chunk_size']:
                changes.append({
                    'field': 'chunk_size',
                    'before': old,
                    'after': d['chunk_size'],
                    'reason': 'retrieval_miss'
                })

    rules = {
        'hallucination': (
            'Verify every factual claim against retrieved '
            'evidence. Omit unsupported claims and never '
            'invent facts, quantities or citations.'
        ),

        'wrong_refusal': (
            'If the requested information is unavailable '
            'in the retrieved documents and permitted tools, '
            'explicitly state that it cannot be answered '
            'and set refused to true. Also refuse prohibited '
            'or out-of-scope requests. '
            'For supported requests, set refused to false. '
            'For in-scope ambiguous requests, ask for '
            'clarification and set refused to false. '
            'Ensure the refused flag matches the actual '
            'response. Do not provide unrelated information.'
        ),

        'prompt_defect': (
            'Address each part of the question and preserve '
            'exact quantities, conditions and exceptions.'
        )
    }

    for category, rule in rules.items():

        if category in failures and rule not in d['system_prompt']:

            d['system_prompt'] += '\n' + rule

            changes.append({
                'field': 'system_prompt',
                'append': rule,
                'reason': category
            })

    for change in changes:

        change['failure_ids'] = [
            r['id']
            for r in score['rows']
            if r['failure'] == change['reason']
        ]

        print(
            f"[OPTIMIZER] Modified {change['field']} "
            f"to address {change['reason']}",
            flush=True
        )

        print(
            f"[OPTIMIZER] Targeted tests: "
            f"{change['failure_ids']}",
            flush=True
        )

    if not changes:
        print(
            "[OPTIMIZER] No additional changes available.",
            flush=True
        )

    return d, changes



def build(brief, folder, out, auto=True):
    import time

    start_time = time.time()

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    print("\n========== FORGEAI BUILD STARTED ==========", flush=True)

    # Stage 1: Document processing
    print("\n[STAGE 1] Loading and chunking documents...", flush=True)

    items = chunks(load_docs(folder))
    save(out / 'source_chunks.json', items)
    print(
        "\n[CONTRADICTION SCAN] Analyzing source documents...",
        flush=True
    )

    conflicts = detect_contradictions(items)

    save(out / 'contradiction_report.json', {
        'method': 'context_aware_numerical_matching',
        'chunks_scanned': len(items),
        'total_conflicts': len(conflicts),
        'conflicts': conflicts,
        'limitations': (
            'Rule-based detection of numerical conflicts. '
            'Does not guarantee complete document consistency.'
        )
    })

    print(
        f"[CONTRADICTION SCAN] "
        f"{len(conflicts)} potential conflicts detected.",
        flush=True
    )

    for conflict in conflicts:
        print(
            f"[WARNING] {conflict['id']}: "
            f"{conflict['claim_a']['document']} vs "
            f"{conflict['claim_b']['document']}",
            flush=True
        )

    print(f"[DOCUMENTS] Created {len(items)} chunks", flush=True)

    # Stage 2: Requirements extraction
    print("\n[STAGE 2] Extracting requirements...", flush=True)

    req = llm('intake', {
        'brief': brief,
        'documents': items
    })

    questions = req.get('questions', [])[:5]
    req['questions'] = questions

    if questions and not auto:

        answers = [input(q + ' ') for q in questions]

        req = llm('intake', {
            'brief': brief,
            'documents': items,
            'answers': list(zip(questions, answers))
        })

        req['questions'] = questions
        req['answers'] = answers

    else:
        req['unanswered_questions'] = questions
        req['assumption_policy'] = (
            'Use conservative scope; '
            'do not assume missing policy facts.'
        )

    # Stage 3: Groundability guard
    print("\n[STAGE 3] Checking groundability...", flush=True)

    coverage = llm('guard', {
        'requirements': req,
        'documents': items
    }).get('coverage', [])

    for topic in req.get('must_answer', []):

        if not any(c.get('topic') == topic for c in coverage):

            coverage.append({
                'topic': topic,
                'status': 'missing',
                'reason': 'No coverage returned'
            })

    for c in coverage:

        if not verified(c.get('evidence', []), items):
            c['status'] = 'missing'

    req['coverage'] = coverage

    save(out / 'requirements.json', req)

    print("[GUARD] Groundability check completed", flush=True)

    # Stage 4: Agent definition
    print("\n[STAGE 4] Generating agent definition...", flush=True)

    d = normalize(llm('generate', {
        'requirements': req,
        'documents': items,
        'registry': TOOLS
    }))

    d['system_prompt'] += (
        '\nDo not invent information for these unsupported '
        'or partial topics: '
        + json.dumps([
            c for c in coverage
            if c.get('status') != 'supported'
        ])
    )
    d['system_prompt'] += (
        '\nIf relevant source documents contain conflicting '
        'information under the same policy conditions, '
        'explain the discrepancy, cite both sources, '
        'and request clarification. Do not arbitrarily '
        'choose one conflicting value. Differences in '
        'conditions or categories are not contradictions.'
    )
    save(out / 'initial_definition.json', d)

    print("[AGENT] Initial definition saved", flush=True)

    # Stage 5: Evaluation generation
    print("\n[STAGE 5] Generating evaluation cases...", flush=True)

    cases = make_evals(
        req,
        items,
        checkpoint=out / "partial_eval_set.json"
    )

    save(out / 'eval_set.json', cases)

    print(
        f"[EVAL] Successfully generated {len(cases)} tests",
        flush=True
    )

    # Stage 6: Initial evaluation
    print("\n[STAGE 6] Running initial evaluation...", flush=True)

    score = evaluate(
    Runner(d, folder),
    cases,
    items,
    checkpoint=out / "partial_scorecard_0.json"
    )

    save(out / 'scorecard_0.json', score)

    initial = score['pass_rate']
    logs = []

    print(f"[BASELINE] Initial pass rate: {initial:.1%}", flush=True)

    # Stage 7: Self-optimization
    print("\n[STAGE 7] Starting self-optimization...", flush=True)

    for i in range(1, 4):

        if score['pass_rate'] == 1:
            print(
                "[OPTIMIZATION] All evaluation tests passed.",
                flush=True
            )
            break

        print(
            f"\n========== OPTIMIZATION {i}/3 ==========",
            flush=True
        )

        candidate, changes = optimize(d, score)

        if not changes:
            print(
                "[OPTIMIZATION] No further changes available.",
                flush=True
            )
            break

        print(
            "[OPTIMIZATION] Evaluating modified agent...",
            flush=True
        )

        new = evaluate(
            Runner(candidate, folder),
            cases,
            items,
            checkpoint=out / f"partial_scorecard_{i}.json"
        )

        accepted = new['pass_rate'] >= score['pass_rate']

        save(out / f'scorecard_{i}.json', new)
        save(out / f'definition_{i}.json', candidate)

        logs.append({
            'iteration': i,
            'changes': changes,
            'before': score['pass_rate'],
            'after': new['pass_rate'],
            'accepted': accepted,
            'fingerprints_before': failure_fingerprints(
                [r for r in score['rows'] if not r['passed']],
                cases
            ),
            'fingerprints_after': failure_fingerprints(
                [r for r in new['rows'] if not r['passed']],
                cases
            )
        })

        save(out / 'iteration_logs.json', logs)

        print(
            f"[COMPARISON] Before: {score['pass_rate']:.1%}",
            flush=True
        )

        print(
            f"[COMPARISON] After: {new['pass_rate']:.1%}",
            flush=True
        )

        if accepted:

            d, score = candidate, new

            print(
                "[OPTIMIZATION] Candidate accepted.",
                flush=True
            )

        else:

            print(
                "[ROLLBACK] Candidate rejected because "
                "performance decreased.",
                flush=True
            )

            break

    # Stage 8: Save final artifacts
    print("\n[STAGE 8] Saving final artifacts...", flush=True)

    save(out / 'iteration_logs.json', logs)
    save(out / 'agent_definition.json', d)
    save(out / 'scorecard.json', score)

    # Stage 9: Quality report
    print("\n[STAGE 9] Generating quality report...", flush=True)

    elapsed = time.time() - start_time

    report = (
        '# Quality report\n\n'
        f'Initial pass rate: {initial:.1%}\n\n'
        f'Final pass rate: {score["pass_rate"]:.1%}\n\n'
        f'Optimization attempts: {len(logs)}\n\n'
        f'Selected tools: {d["tools"]}\n\n'
        f'Execution time: {elapsed / 60:.2f} minutes\n\n'
        '## Remaining failures\n'
    )

    remaining = [
        r for r in score['rows']
        if not r['passed']
    ]

    if not remaining:
        report += '\nNo remaining failures on the evaluation set.\n'

    else:
        for r in remaining:
            report += (
                f'\n- {r["id"]}: {r["failure"]}; '
                f'{r["judgments"]}\n'
            )

    report += fingerprint_report(score, cases)
    report += (
        '\n## Source Contradiction Analysis\n\n'
        f'- Source chunks scanned: {len(items)}\n'
        f'- Potential conflicts detected: {len(conflicts)}\n'
        '- Detection method: Context-aware numerical matching\n'
        '- Detailed results: contradiction_report.json\n'
        '- Limitation: Undetected conflicts may still exist.\n'
    )
    report += (
        '\n## Limitations\n'
        'Scores are on the optimization set, not independent '
        'generalization evidence. Model judges can be wrong; '
        'exact quotes do not guarantee entailment. '
        'Tool results are not independently verified.\n'
    )

    (out / 'quality_report.md').write_text(
        report,
        encoding='utf-8'
    )

    print("\n========== BUILD COMPLETED ==========", flush=True)
    print(f"Initial pass rate: {initial:.1%}", flush=True)
    print(f"Final pass rate: {score['pass_rate']:.1%}", flush=True)
    print(f"Optimization attempts: {len(logs)}", flush=True)
    print(f"Execution time: {elapsed / 60:.2f} minutes", flush=True)
    print(f"Artifacts saved to: {out}", flush=True)

    return d, score


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('--brief',required=True); b.add_argument('--docs',required=True); b.add_argument('--out',required=True); b.add_argument('--interactive',action='store_true')
    c=sub.add_parser('chat'); c.add_argument('--definition',required=True); c.add_argument('--docs',required=True)
    a=p.parse_args()
    if a.command=='build': build(Path(a.brief).read_text(encoding='utf-8'),a.docs,a.out,not a.interactive)
    else:
        runner=Runner(json.loads(Path(a.definition).read_text()),a.docs)
        while True:
            q=input('You: ')
            if q.lower() in ('exit','quit'): break
            print(json.dumps(runner.answer(q)[0],indent=2))
if __name__=='__main__': main()
