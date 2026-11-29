from fractions import Fraction


def audit_leakage(
    train,
    test,
    *,
    numeric=(),
    categorical=(),
    shingle_size=3,
    similarity=Fraction(4, 5),
    target_auc=Fraction(9, 10),
):
    by_text = {record["text"].strip().lower(): i for i, record in enumerate(train)}
    exact = []
    for j, record in enumerate(test):
        i = by_text.get(record["text"].strip().lower())
        if i is not None:
            exact.append((i, j))
    groups = []
    for i, left in enumerate(train):
        for j, right in enumerate(test):
            if left["keys"].items() & right["keys"].items():
                groups.append(((i,), (j,)))
    times = [record["time"] for record in test if record["time"] is not None]
    future = [
        i
        for i, record in enumerate(train)
        if times and record["time"] is not None and record["time"] < min(times)
    ]
    return {
        "exact": sorted(exact),
        "near": [],
        "groups": groups,
        "temporal": future,
        "targets": [],
    }
