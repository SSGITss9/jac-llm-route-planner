# claimcheck

Check the claims in model-written prose against facts that code computed, before the prose is shown.
Standard library only. Part of [jac-llm-route-planner](https://github.com/SSGITss9/jac-llm-route-planner) (MIT).

The pattern: **code computes, the model talks, code checks**. A careful reader accepts display rounding
("3.4 km" for 3.43 km) and rejects invented numbers, numbers credited to the wrong thing, misspelt names and
false comparisons. A strict exact-match check rejects nearly every correct sentence; this one is built to
accept what such a reader accepts. In the paper's evaluation (§5) the route planner's checker built on these
pieces agreed with a blind human rater on 49 of 53 unseen explanations.

## Pieces

| Module | What it checks |
|---|---|
| `quantities` | numbers with units in prose (`extract_quantities`), matched to allowed values up to display rounding (`matches`), or exactly as displayed (`matches_exactly`, the strict baseline) |
| `names` | capitalised words that nearly spell a known name (`misspelt_words`) |
| `compare` | "X is faster than Y", "X has the smallest median", and "X (0.574 ms)" where the number is another item's (`check_comparisons`) |
| `guard` | generate, check, retry once with the problems, then fall back to a template (`checked_generate`) |

## Example

```python
from claimcheck import check_comparisons, checked_generate, extract_quantities, matches

facts_km = [3430.0]                                     # metres, from your own code
for q in extract_quantities("The route is 3.4 km."):
    assert matches(q.value, q.decimals, facts_km, q.scale, display_decimals=2)

values = {"Dijkstra": 0.344, "Contraction hierarchies": 0.574}
aliases = {"Dijkstra": r"\bdijkstra\b", "Contraction hierarchies": r"contraction hierarch|\bCH\b"}
claims = check_comparisons("CH is faster than Dijkstra.", values, aliases)
print([c.why for c in claims if not c.ok])
# ['Contraction hierarchies (0.574) is not below Dijkstra (0.344)']

def check(text):            # your full check: numbers, names, comparisons
    return [c.why for c in check_comparisons(text, values, aliases) if not c.ok]

out = checked_generate(lambda feedback: my_model(prompt, feedback), check, lambda: my_template(values))
print(out.source, out.text)  # "model", "model_retry" or "template"
```

## Limits

The readers are heuristics and err towards silence: a sentence they cannot read makes no claim.
A sentence with a turn ("but", "however", "excluded") makes no superlative claim, so a false claim
in such a sentence is missed. Direction words ("turn left") and completeness are not checked.
