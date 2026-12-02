import pg8000
from config import DB


def connect():
    return pg8000.connect(**DB)


def rows_as_dicts(cur):
    """Turn the rows of the last query into a list of dictionaries."""
    names = [c[0].decode() if isinstance(c[0], bytes) else c[0] for c in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]
