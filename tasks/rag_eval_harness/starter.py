from collections import Counter


def _positions(spans):
    return {(doc, index) for doc, start, stop in spans for index in range(start, stop)}


def evaluate(documents, cases):
    rows = []
    for case in cases:
        gold = _positions(case["gold"])
        got = _positions(case["retrieved"])
        shared = len(gold & got)
        candidate = case["prediction"].lower().split()
        answer = case["answers"][0].lower().split()
        em = float(candidate == answer)
        overlap = sum((Counter(candidate) & Counter(answer)).values())
        f1 = 2 * overlap / (len(candidate) + len(answer) or 1)
        rows.append(
            dict(
                recall=shared / (len(gold) or 1),
                precision=shared / (len(got) or 1),
                em=em,
                f1=f1,
                label="both_fine" if em else "generation_miss",
            )
        )

    return {
        "rows": rows,
        "means": {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("recall", "precision", "em", "f1")
        },
        "ablations": {},
    }
