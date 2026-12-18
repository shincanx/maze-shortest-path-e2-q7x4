import os

_MARK = bytes(3 if i in (35, 10) else 0 for i in range(256))
_OPEN1 = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))
_OPEN01 = bytes(1 if i in (46, 83, 69) else 0 for i in range(256))
_VA = bytes(49 if i == 1 else 48 for i in range(256))
_VB = bytes(49 if i == 2 else 48 for i in range(256))


def segment_solve(m, W, R, C, sr, sc, er, ec):
    # Shortest path on the graph of horizontal open runs. Nodes are
    # (run, critical column) where critical columns are run endpoints and
    # the S/E columns; horizontal edges join neighbouring critical columns
    # in a run, vertical edges join runs in adjacent rows at a shared
    # critical column inside their overlap. Returns None to fall back.
    import bisect
    import heapq
    cap_runs = 4 * R + 64
    runs = []
    crit = {sc, ec}
    for r in range(R):
        row = m[r * W:r * W + C]
        c = 0
        for part in row.split(b'#'):
            ln = len(part)
            if ln:
                c2 = c + ln - 1
                runs.append((r, c, c2))
                crit.add(c)
                crit.add(c2)
                if len(runs) > cap_runs:
                    return None
            c += ln + 1
    crit = sorted(crit)
    node_id = {}
    adj = []
    run_nodes = []
    cap_nodes = 64 * R + 1024
    for i, (r, c1, c2) in enumerate(runs):
        lo = bisect.bisect_left(crit, c1)
        hi = bisect.bisect_right(crit, c2)
        lst = []
        for c in crit[lo:hi]:
            nid = len(adj)
            node_id[(i, c)] = nid
            adj.append([])
            lst.append((c, nid))
            if len(adj) > cap_nodes:
                return None
        run_nodes.append(lst)
        for (c_a, id_a), (c_b, id_b) in zip(lst, lst[1:]):
            w = c_b - c_a
            adj[id_a].append((id_b, w))
            adj[id_b].append((id_a, w))
    rows = {}
    s_run = e_run = -1
    for i, (r, c1, c2) in enumerate(runs):
        rows.setdefault(r, []).append(i)
        if r == sr and c1 <= sc <= c2:
            s_run = i
        if r == er and c1 <= ec <= c2:
            e_run = i
    for r, idxs in rows.items():
        below = rows.get(r + 1)
        if not below:
            continue
        i = j = 0
        while i < len(idxs) and j < len(below):
            ra, a1, a2 = runs[idxs[i]]
            rb, b1, b2 = runs[below[j]]
            lo = a1 if a1 > b1 else b1
            hi = a2 if a2 < b2 else b2
            if lo <= hi:
                for c, nid in run_nodes[idxs[i]]:
                    if lo <= c <= hi:
                        other = node_id.get((below[j], c))
                        if other is not None:
                            adj[nid].append((other, 1))
                            adj[other].append((nid, 1))
            if a2 < b2:
                i += 1
            else:
                j += 1
    start = node_id[(s_run, sc)]
    goal = node_id[(e_run, ec)]
    dist = [-1] * len(adj)
    dist[start] = 0
    heap = [(0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d != dist[u]:
            continue
        if u == goal:
            return d
        for v, w in adj[u]:
            nd = d + w
            if dist[v] < 0 or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return -1


def bitset_phase(m, marks, fa, fb, da, db, W, N):
    # Bidirectional BFS over Python integers used as bit sets, one bit per
    # cell. The bit for position p is 1 << (N-1-p); expanding a frontier a
    # level is four shifts and masks. Sides expand in batches of four
    # levels; the first contact with the other side's visited set gives
    # the exact distance because the visited sets were disjoint before.
    open_bits = int(m.translate(_OPEN1), 2)
    core = bytes(marks[W:W + N])
    vis_a = int(core.translate(_VA), 2)
    vis_b = int(core.translate(_VB), 2)
    front_a = 0
    for pos in fa:
        front_a |= 1 << (N - 1 - (pos - W))
    front_b = 0
    for pos in fb:
        front_b |= 1 << (N - 1 - (pos - W))
    avail_a = open_bits & ~vis_a
    avail_b = open_bits & ~vis_b
    while front_a and front_b:
        for _ in range(4):
            if not front_a:
                return -1
            da += 1
            f = front_a
            f = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & avail_a
            if f & vis_b:
                return da + db
            vis_a |= f
            avail_a ^= f
            front_a = f
        for _ in range(4):
            if not front_b:
                return -1
            db += 1
            f = front_b
            f = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & avail_b
            if f & vis_a:
                return da + db
            vis_b |= f
            avail_b ^= f
            front_b = f
    return -1


def solve_maze(m):
    # m: bytes, rows joined by \n, no trailing newline
    nl = m.find(b'\n')
    C = len(m) if nl < 0 else nl
    W = C + 1
    N = len(m)
    S = m.find(b'S')
    E = m.find(b'E')
    sr, sc = divmod(S, W)
    er, ec = divmod(E, W)
    manh = abs(er - sr) + abs(ec - sc)
    if manh == 1:
        return 1
    # Monotone dive on the raw bytes: DFS using only moves that reduce the
    # Manhattan distance. Reaching E this way proves the answer is manh.
    if manh >= 8:
        dr = W if er > sr else -W
        dc = 1 if ec > sc else -1
        rr = abs(er - sr)
        rc = abs(ec - sc)
        seen = {S}
        stack = [(S, rr, rc)]
        cap = 2048 + 2 * manh
        pops = 0
        while stack:
            pos, a, b = stack.pop()
            pops += 1
            if pops > cap:
                break
            if pos == E:
                return manh
            # Push the smaller-remaining move first so the larger-remaining
            # move is explored first (diagonal zigzag in open grids).
            if a and b:
                if a >= b:
                    n = pos + dc
                    if m[n] != 35 and n not in seen:
                        seen.add(n)
                        stack.append((n, a, b - 1))
                    n = pos + dr
                    if m[n] != 35 and n not in seen:
                        seen.add(n)
                        stack.append((n, a - 1, b))
                else:
                    n = pos + dr
                    if m[n] != 35 and n not in seen:
                        seen.add(n)
                        stack.append((n, a - 1, b))
                    n = pos + dc
                    if m[n] != 35 and n not in seen:
                        seen.add(n)
                        stack.append((n, a, b - 1))
            elif a:
                n = pos + dr
                if m[n] != 35 and n not in seen:
                    seen.add(n)
                    stack.append((n, a - 1, b))
            elif b:
                n = pos + dc
                if m[n] != 35 and n not in seen:
                    seen.add(n)
                    stack.append((n, a, b - 1))
    # Segment graph when rows hold few open runs (serpentines, wall lines):
    # sample rows to estimate runs per row before committing to it.
    R = (N + 1) // W
    if N >= 20000 and R >= 8:
        step = R // 16 or 1
        sampled = 0
        run_count = 0
        for r in range(0, R, step):
            t = m[r * W:r * W + C].translate(_OPEN01)
            run_count += t.count(b'\x00\x01') + t[0]
            sampled += 1
        if run_count <= 2.5 * sampled:
            ans = segment_solve(m, W, R, C, sr, sc, er, ec)
            if ans is not None:
                return ans
    # Padded marks: 0 open, 1 = A visited, 2 = B visited, 3 = wall. The
    # padding rows and the newline marks stop moves wrapping off the grid.
    marks = bytearray(b'\x03' * W)
    marks += m.translate(_MARK)
    marks += b'\x03' * W
    s = S + W
    e = E + W
    # Bidirectional BFS over cell level lists, expanding the smaller
    # frontier; switch to the bitset phase if the frontier grows large.
    marks[s] = 1
    marks[e] = 2
    fa = [s]
    fb = [e]
    da = 0
    db = 0
    switch_at = max(96, N // 512) if N > 12000 else 1 << 30
    visited = 2
    while fa and fb:
        if visited > 40000 and type(marks) is bytearray:
            # List indexing beats bytearray indexing in a long search.
            marks = list(marks)
        if len(fa) <= len(fb):
            if len(fa) > switch_at:
                return bitset_phase(m, marks, fa, fb, da, db, W, N)
            da += 1
            nf = []
            ap = nf.append
            mk = marks
            for pos in fa:
                n = pos + 1
                v = mk[n]
                if not v:
                    mk[n] = 1
                    ap(n)
                elif v == 2:
                    return da + db
                n = pos - 1
                v = mk[n]
                if not v:
                    mk[n] = 1
                    ap(n)
                elif v == 2:
                    return da + db
                n = pos + W
                v = mk[n]
                if not v:
                    mk[n] = 1
                    ap(n)
                elif v == 2:
                    return da + db
                n = pos - W
                v = mk[n]
                if not v:
                    mk[n] = 1
                    ap(n)
                elif v == 2:
                    return da + db
            fa = nf
            visited += len(nf)
        else:
            if len(fb) > switch_at:
                return bitset_phase(m, marks, fa, fb, da, db, W, N)
            db += 1
            nf = []
            ap = nf.append
            mk = marks
            for pos in fb:
                n = pos + 1
                v = mk[n]
                if not v:
                    mk[n] = 2
                    ap(n)
                elif v == 1:
                    return da + db
                n = pos - 1
                v = mk[n]
                if not v:
                    mk[n] = 2
                    ap(n)
                elif v == 1:
                    return da + db
                n = pos + W
                v = mk[n]
                if not v:
                    mk[n] = 2
                    ap(n)
                elif v == 1:
                    return da + db
                n = pos - W
                v = mk[n]
                if not v:
                    mk[n] = 2
                    ap(n)
                elif v == 1:
                    return da + db
            fb = nf
            visited += len(nf)
    return -1


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), 'rb') as fh:
        data = fh.read()
    answers = []
    for m in data.rstrip(b'\n').split(b'\n\n'):
        answers.append(str(solve_maze(m)))
    stem = os.path.splitext(os.path.basename(name))[0]
    os.environ.setdefault('MAKEFUN_OUTPUT_DIR', '/output')
    with open(os.path.join(os.environ['MAKEFUN_OUTPUT_DIR'],
                           stem + '.out'), 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
