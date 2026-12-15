"""Local parity with encourage NumberMatch.compute_exact_score at 31fdb06."""

import math


def match(prediction, reference):
    try:
        p, r = abs(float(prediction)), abs(float(reference))
    except (ValueError, TypeError):
        return False
    if not math.isfinite(p) or not math.isfinite(r):
        return False
    if min(p, r) < 0.01:
        return max(p, r) < 0.01
    ratio = p / r
    if not math.isfinite(ratio):
        return False
    scaled = ratio * 0.1 ** math.floor(math.log10(ratio))
    if scaled > 5:
        scaled *= 0.1
    return abs(scaled - 1) < 0.01


def metrics(predictions, references):
    if not references or predictions.keys() != references.keys():
        raise ValueError("Expected a prediction or explicit abstention for every ID")
    correct = exact = missing = 0
    for key, ref in references.items():
        prediction = predictions[key]
        correct += match(prediction, ref)
        missing += prediction is None
        try:
            exact += float(prediction) == float(ref)
        except (ValueError, TypeError):
            continue
    return {
        "n": len(references),
        "matches": correct,
        "nm": correct / len(references),
        "signed_numeric_equal": exact,
        "abstained_or_invalid": missing,
    }
