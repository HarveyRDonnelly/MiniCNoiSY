"""Levenshtein edit distance computation and edit operation path extraction."""
from typing import List, Literal


class TableCell(object):
    EditTypes = Literal['del', 'ins', 'match', 'sub', 'first']

    def __init__(self, cost: int = 0, trace: EditTypes = 'first'):
        super().__init__()
        self.cost, self.trace = cost, trace


def build_table(n_ref: int, n_hyp: int) -> List[List[TableCell]]:
    table = []
    for i in range(n_ref + 1):
        if i == 0:
            row = [TableCell(cost=j, trace="ins") for j in range(n_hyp + 1)]
        else:
            row = [TableCell() for _ in range(n_hyp + 1)]
            row[0] = TableCell(cost=i, trace="del")
        table.append(row)
    table[0][0] = TableCell(cost=0, trace="first")
    assert isinstance(table, list) and all(
        isinstance(row, list) and all(isinstance(cell, TableCell) for cell in row) for row in table)
    return table


def fill_cell(i: int, j: int, table: List[List[TableCell]], ref: List[str], hyp: List[str]) -> None:
    mismatch = 0 if ref[i - 1] == hyp[j - 1] else 1
    edit_type = 'match' if ref[i - 1] == hyp[j - 1] else 'sub'

    candidates = []
    if i > 0:
        candidates.append((table[i - 1][j].cost + 1, 'del'))
    if j > 0:
        candidates.append((table[i][j - 1].cost + 1, 'ins'))
    if i > 0 and j > 0:
        candidates.append((table[i - 1][j - 1].cost + mismatch, edit_type))

    candidates = sorted(candidates, key=lambda x: x[0])
    min_cost, best_op = candidates[0]

    op_priority = ['match', 'sub', 'ins', 'del']
    idx = 1
    while idx < len(candidates) and candidates[idx][0] == min_cost:
        if op_priority.index(candidates[idx][1]) < op_priority.index(best_op):
            best_op = op_priority[op_priority.index(candidates[idx][1])]
        idx += 1

    table[i][j] = TableCell(cost=min_cost, trace=best_op)


def trace_back(table):
    wer = 0.0
    deletions = 0
    substitutions = 0
    insertions = 0

    n_ref = len(table) - 1
    n_hyp = len(table[0]) - 1

    if n_ref <= 0 or n_hyp <= 0:
        wer = float("inf")
    else:
        wer = table[n_ref][n_hyp].cost / n_ref

    i, j = n_ref, n_hyp
    path = []

    while i > 0 or j > 0:
        op = table[i][j].trace
        path.append(op)
        if op == 'sub':
            substitutions += 1
        elif op == 'del':
            deletions += 1
        elif op == 'ins':
            insertions += 1
        i, j = step_back(table, i, j)

    return (wer, path, deletions, substitutions, insertions)


def step_back(table, i, j):
    curr_cost = table[i][j].cost

    if i == 0:
        return i, j - 1
    if j == 0:
        return i - 1, j
    if table[i - 1][j - 1].cost < curr_cost:
        return i - 1, j - 1
    if table[i][j - 1].cost < curr_cost:
        return i, j - 1
    if table[i - 1][j].cost < curr_cost:
        return i - 1, j
    if table[i - 1][j - 1].cost == curr_cost:
        return i - 1, j - 1
    if table[i][j - 1].cost == curr_cost:
        return i, j - 1
    if table[i - 1][j].cost == curr_cost:
        return i - 1, j

    raise ValueError("THIS SHOULD NEVER HAPPEN")


def levenshtein(ref, hyp):
    n_ref, n_hyp = len(ref), len(hyp)
    table = build_table(n_ref, n_hyp)
    for i in range(1, n_ref + 1):
        for j in range(1, n_hyp + 1):
            fill_cell(i, j, table, ref, hyp)
    return trace_back(table)


def logistic_lev_path(ref, hyp):
    _, path, _, _, _ = levenshtein(ref, hyp)
    logistic_path = []
    for op in path:
        if op == 'match':
            logistic_path.append('high')
        elif op in ('sub', 'ins'):
            logistic_path.append('low')
    return logistic_path


def multiclass_lev_path(ref, hyp):
    _, path, _, _, _ = levenshtein(ref, hyp)
    return path


def complete_lev_path(ref, hyp):
    _, path, _, _, _ = levenshtein(ref, hyp)
    return path


if __name__ == "__main__":
    ref = 'public service electric and gas company the public service electric and gas company is a regulated gas and electric utility company serving the state of new jersey and it is new jersey is oldest and largest investor owned utility company dot the public service electric and gas company was established in nineteen twenty eight and was originally a subsidiary of the new jersey based public service corporation'.split(' ')
    hyp = 'thank you'.split(' ')

    log_path = logistic_lev_path(ref, hyp)
    mc_path = multiclass_lev_path(ref, hyp)
    complete_path = complete_lev_path(ref, hyp)

    print(f'lev_handler check: '
          f'LOGISTIC_PATH={log_path}, '
          f'MULTICLASS_PATH={mc_path}')
