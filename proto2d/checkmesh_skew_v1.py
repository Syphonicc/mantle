"""Read the highly skewed face count from an OpenFOAM checkMesh log."""
import re


def skew_faces(log):
    """Return a count, or None if the log has no recognisable skewness result."""
    # v2512 prints the count before the label on the Max skewness line.
    match = re.search(r'\b(\d+)[ \t]+highly skew(?:ed)? faces?\b', log)
    if not match:
        # Keep the label-first format supported by the shape suites.
        match = re.search(r'\bhighly skew(?:ed)? faces?\b[^:\n]*:[ \t]*(\d+)\b', log)
    if match:
        return int(match.group(1))
    if re.search(r'Max skewness\s*=\s*\S+\s+OK\b', log):
        return 0
    return None
