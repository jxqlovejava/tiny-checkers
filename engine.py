# Tiny checkers engine v2 (readable source; main.py is the packed form).
# v2 change vs v1: an iterative-deepening pass that runs out of nodes is
# aborted via the Timeout exception below, so the move returned is always
# from the last COMPLETED pass (v1 let a 1-ply partial pass overwrite it).
# 8x8 English draughts, OpenSpiel dialect: compulsory captures with free
# choice among them, multi-jumps are one move, crowning ends the move,
# no flying kings, a side with no legal move loses.
# Search: negamax alpha-beta, transposition table, capture quiescence,
# fixed node budget (never a clock, no randomness) so replays match.
import json
import os
import sys
import urllib.request

FILES = "abcdefgh"
# Square i (0..31): rank r = i//4 (0 = rank 1, Black's home side),
# file f = 2*(i%4) + (r&1). Dark squares only.
FR = [(2 * (i % 4) + ((i // 4) & 1), i // 4) for i in range(32)]
IDX = {}
for _i, (_f, _r) in enumerate(FR):
    IDX[(_f, _r)] = _i
DIRS = ((-1, -1), (1, -1), (-1, 1), (1, 1))
# NB[i][d] = neighbour square in direction d, or -1; JB[i][d] = landing
# square of a jump in direction d (two steps), or -1.
NB = [[-1] * 4 for _ in range(32)]
JB = [[-1] * 4 for _ in range(32)]
for _i, (_f, _r) in enumerate(FR):
    for _d, (_df, _dr) in enumerate(DIRS):
        _f1, _r1 = _f + _df, _r + _dr
        if 0 <= _f1 < 8 and 0 <= _r1 < 8:
            NB[_i][_d] = IDX[(_f1, _r1)]
            _f2, _r2 = _f + 2 * _df, _r + 2 * _dr
            if 0 <= _f2 < 8 and 0 <= _r2 < 8:
                JB[_i][_d] = IDX[(_f2, _r2)]

BUDGET = 15000  # nodes per move, counted cumulatively across the
# iterative-deepening passes; calibrated against practice trials
# (trial-0 Elo 949 with this budget; the eval function, not depth,
# is the known gap to the kit ladder's nodes-125k reference at 1385)


def sq_name(i):
    f, r = FR[i]
    return FILES[f] + str(r + 1)


def captures_from(b, i, piece):
    """All capture sequences (tuples of squares) for the piece on i."""
    black = piece in "bB"
    king = piece in "BW"
    if king:
        dirs = (0, 1, 2, 3)
    elif black:
        dirs = (2, 3)  # dr = +1
    else:
        dirs = (0, 1)  # dr = -1
    out = []

    def dfs(board, sq, path):
        extended = False
        for d in dirs:
            mid = NB[sq][d]
            land = JB[sq][d]
            if mid < 0 or land < 0:
                continue
            victim = board[mid]
            if victim == "." or (victim in "bB") == black:
                continue
            if board[land] != ".":
                continue
            extended = True
            nb = board[:]
            nb[sq] = "."
            nb[mid] = "."
            nb[land] = piece
            lr = FR[land][1]
            if not king and ((black and lr == 7) or (not black and lr == 0)):
                out.append(tuple(path + [land]))  # crowned: move ends
            else:
                dfs(nb, land, path + [land])
        if not extended and len(path) > 1:
            out.append(tuple(path))

    dfs(b, i, [i])
    return out


def gen_moves(b, side):
    """Legal moves as tuples of squares. Captures are compulsory."""
    black = side == "b"
    caps = []
    quiet = []
    for i in range(32):
        p = b[i]
        if p == "." or (p in "bB") != black:
            continue
        caps.extend(captures_from(b, i, p))
        if p in "BW":
            dirs = (0, 1, 2, 3)
        elif black:
            dirs = (2, 3)
        else:
            dirs = (0, 1)
        for d in dirs:
            n = NB[i][d]
            if n >= 0 and b[n] == ".":
                quiet.append((i, n))
    return caps if caps else quiet


def apply(b, move):
    nb = b[:]
    piece = nb[move[0]]
    nb[move[0]] = "."
    for a, c in zip(move, move[1:]):
        fa, ra = FR[a]
        fc, rc = FR[c]
        if abs(fa - fc) == 2:  # a jump: remove the jumped piece
            nb[IDX[((fa + fc) // 2, (ra + rc) // 2)]] = "."
    end = move[-1]
    lr = FR[end][1]
    if piece == "b" and lr == 7:
        piece = "B"
    elif piece == "w" and lr == 0:
        piece = "W"
    nb[end] = piece
    return nb


def evaluate(b):
    """Score from Black's perspective."""
    s = 0
    for i in range(32):
        p = b[i]
        if p == ".":
            continue
        f, r = FR[i]
        centre = 1 if 2 <= f <= 5 and 2 <= r <= 5 else 0
        if p == "b":
            s += 100 + 5 * r + 4 * centre + (6 if r == 0 else 0)
        elif p == "w":
            s -= 100 + 5 * (7 - r) + 4 * centre + (6 if r == 7 else 0)
        elif p == "B":
            s += 285 + 6 * centre
        else:
            s -= 285 + 6 * centre
    return s


TT = {}
NODES = [0]


class Timeout(Exception):
    """Node budget exhausted mid-pass: abort the pass, keep the last
    completed pass's move. Without this, the final (incomplete) pass
    overwrites the root TT entry with 1-ply static-eval garbage."""


def qsearch(b, side, alpha, beta):
    """Capture-only search: a leaf is never a position with a capture."""
    NODES[0] += 1
    if NODES[0] > BUDGET:
        raise Timeout
    stand = evaluate(b) if side == "b" else -evaluate(b)
    black = side == "b"
    caps = []
    for i in range(32):
        p = b[i]
        if p != "." and (p in "bB") == black:
            caps.extend(captures_from(b, i, p))
    if not caps:
        return stand
    if stand >= beta:
        return beta
    if stand > alpha:
        alpha = stand
    nxt = "w" if side == "b" else "b"
    for mv in caps:
        v = -qsearch(apply(b, mv), nxt, -beta, -alpha)
        if v >= beta:
            return beta
        if v > alpha:
            alpha = v
    return alpha


def search(b, side, depth, alpha, beta, ply):
    NODES[0] += 1
    if NODES[0] > BUDGET:
        raise Timeout
    if depth <= 0:
        return qsearch(b, side, alpha, beta)
    key = ("".join(b), side)
    ent = TT.get(key)
    tt_move = None
    if ent is not None:
        ed, ev, ef, tt_move = ent
        if ed >= depth:
            if ef == 0:
                return ev
            if ef == 1 and ev > alpha:
                alpha = ev
            elif ef == 2 and ev < beta:
                beta = ev
            if alpha >= beta:
                return ev
    moves = gen_moves(b, side)
    if not moves:
        return -100000 + ply  # no legal move loses; prefer slower losses
    # Order: TT move first, then captures by pieces taken (kings first),
    # then the rest. Victim value speeds up cutoffs: a king taken (3)
    # outranks a man (1), so the search sees the forcing lines first.
    def rank(mv):
        taken = 0
        val = 0
        for a, c in zip(mv, mv[1:]):
            if abs(FR[a][0] - FR[c][0]) == 2:
                taken += 1
                mid = IDX[((FR[a][0] + FR[c][0]) // 2, (FR[a][1] + FR[c][1]) // 2)]
                val += 3 if b[mid] in "BW" else 1
        return (mv == tt_move, taken, val)

    moves.sort(key=rank, reverse=True)
    nxt = "w" if side == "b" else "b"
    best = -10**9
    best_mv = moves[0]
    a0 = alpha
    for mv in moves:
        v = -search(apply(b, mv), nxt, depth - 1, -beta, -alpha, ply + 1)
        if v > best:
            best, best_mv = v, mv
        if v > alpha:
            alpha = v
        if alpha >= beta:
            break
    flag = 0 if a0 < best < beta else (2 if best <= a0 else 1)
    TT[key] = (depth, best, flag, best_mv)
    return best


def pick(board_str, side):
    b = [c for c in board_str]
    moves = gen_moves(b, side)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    TT.clear()
    NODES[0] = 0
    best = moves[0]
    depth = 4
    try:
        while True:
            # One iterative-deepening pass against the cumulative node
            # count; keep the last COMPLETED pass's best move. A pass
            # that runs out of nodes aborts via Timeout and its partial
            # root entry is never stored, so best stays valid.
            search(b, side, depth, -10**9, 10**9, 0)
            ent = TT.get(("".join(b), side))
            if ent is not None and ent[3] is not None:
                best = ent[3]
            depth += 2
            if depth > 40:
                break
    except Timeout:
        pass
    return best


def main():
    env = os.environ.get("MAKEFUN_ENV_URL") or sys.exit("no env url")

    def post(path, body):
        req = urllib.request.Request(
            env + path,
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req) as res:
            return json.load(res)

    while True:
        g = post("/game", {})
        if g.get("status") == "done":
            return
        pos = g["position"].split()
        move = pick(pos[0], pos[1])
        legal = g.get("legal_moves") or []
        text = "".join(sq_name(i) for i in move) if move else None
        if text not in legal and legal:
            text = legal[0]  # safety net: never forfeit on a movegen bug
        post("/move", {"game": g["game"], "move": text})


if __name__ == "__main__":
    main()
