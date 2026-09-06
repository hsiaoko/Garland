# GAR Form Spec — the ONLY legal shapes of a rule primitive

Authority: Fan et al., "Capturing Associations in Graphs", PVLDB 2020 §2;
Deng et al., ICDE 2022 §2; Xie et al., "Graph Association Analyses for
Early Drug Discovery", PVLDB 2024 §2.

## 1. The carrier: edge table R

The KG is an edge table R with schema:
  R(entity, entity_type, relationship, target, target_type, ticker, year,
    start_date, end_date, source_file, page_id, chunk_id, chunk_text)
Tuple variables (t, s, t0, t1, ...) range over rows of R (one row = one
edge). The topological edges of a graph pattern are join predicates
t0.target = t1.entity.

## 2. Literals — the ONLY building blocks of X and p₀

A literal over Q[x̄] is ONE of the five forms:
  - attribute literal   t.A                    (attribute exists)
  - edge literal        l(t, s)                (edge labeled l)
  - variable literal    t.A = s.B              (join / value equality)
  - constant literal    t.A = c                (exact match to constant c)
  - ML literal          t.A ≈ c  /  t.A ≈ s.B  (semantic/fuzzy match — the
                                                skeleton of Fan's ML literal)

A NATURAL-LANGUAGE SENTENCE IS NOT A LITERAL. A question, an interrogative
clause, or a paraphrase of the user's question can NEVER appear inside X
or p₀. If you catch yourself copying the question text into a rule, stop —
decompose it into literals instead.

## 3. Two forms of a primitive

- Rule (generalized assertion; must pass support/confidence gates):
    φ = Q[x̄](X → p₀)      X = conjunction of literals; p₀ = ONE literal
- Evaluation query (existence / fact assertion; no p₀):
    ψ = Q[x̄](X)  →  answer = h(x̄)   (the satisfying assignment itself)
  X is STILL a conjunction of literals — bind the company, the year, and
  the topic. Never the raw question.

## 4. Legality checklist for X

1. Every conjunct is ONE of the five literals over R's attributes.
2. MINIMAL and DECOMPOSED: topic / object / year / segment become SEPARATE
   literals; never pack a whole proposition into one constant.
3. DECLARATIVE only — interrogative clauses ("whether AIG sold ...",
   "what was the effect of ...") are illegal. Strip the question frame;
   the declarative core becomes a chunk_text ≈ literal.
4. DIRECTION (increase vs decrease) lives ONLY in p₀ as a relationship
   constant (t.relationship = 'negatively_impacts' vs 'increase') —
   never inside X, never buried in prose. X selects the POPULATION
   (topic + object + time); p₀ tests the DIRECTION on that population.
5. ANTI-CIRCULARITY: if p₀ tests a directional relationship, graph_pattern
   must NOT pre-filter that relationship (leave pattern.relationship out,
   or use a neutral one like 'discloses').
6. p₀ must not already appear in X (trivial rules are useless).

## 4b. Constants come from QUERY POINTERS / GROUNDING, not from prose

The prompt carries a QUERY POINTERS section: the sub-question's X/Y phrases
already resolved against the actual stores (real anchor nodes, real neighbor
node names per topic, candidate relations, metric rows, year → source_file
constraints). These are data facts, not suggestions:

1. A constant in t.entity = / t.target ≈ must be a node name LISTED there
   (or in GROUNDING). Never invent a node name from the X/Y prose.
2. A topic flagged "NO graph node" is carried by t.chunk_text ≈ literals
   ONLY — binding it to t.entity/t.target is a guaranteed empty pattern.
3. A year literal t.year = c uses a year the pointer marks as covered;
   a "target year NOT covered" metric is a dead end — say so in premise
   instead of constructing the candidate.
4. metric_keywords are copied from the pointer's "metric rows exist" list
   when one matches the intent — that list is the table's real vocabulary.

## 5. Worked anti-example

Question: "What was the net effect of interest rate derivative hedging
activities on the Corporate & Other segment's 2021 policyholder benefits
and claims ...?"

ILLEGAL — the whole question pasted as X:
    ψ = Q[t](What was the net effect of interest rate derivative hedging
             activities on the Corporate & Other segment's 2021 ...?)

LEGAL — minimal binding literals:
    ψ = Q[t](t.ticker = 'MET' ∧ t.year = 2021
             ∧ t.chunk_text ≈ 'interest rate derivative hedging'
             ∧ t.chunk_text ≈ 'policyholder benefits and claims')

## 6. JSON encoding of literals

  {"var": "t", "attr": "year",   "op": "=", "const": 2021}       t.year = 2021
  {"var": "t", "attr": "entity", "op": "≈", "const": "hedging"}  t.entity ≈ 'hedging'
  {"var": "t", "attr": "target", "op": "=", "other_var": "s",
   "other_attr": "entity"}                                       t.target = s.entity

Attributes usable in literals: entity, entity_type, relationship, target,
target_type, ticker, year, chunk_text.
op "=" = exact (normalized) equality; op "≈" = fuzzy/semantic match
(use ≈ for long entity/metric names, = for year/ticker/relationship/type).
