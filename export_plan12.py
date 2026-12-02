"""Export this repository's frozen PLAN12 pool using native expressions."""
import json
from alphax_benchmark.plan10_export import main


def load_pool(path):
    raw = json.loads(path.read_text())
    from reproduce_table2 import parse_expression
    return raw['exprs'], [parse_expression(s) for s in raw['exprs']]


if __name__ == '__main__':
    main(load_pool)
