import math
import matplotlib.pyplot as plt

S1 = "AGCTAAGATC"
S2 = "CGCTACAACTGGTAC"
T = "CATGCTAATCCGTACTGTAACACG"

ALPHABET = "ACGT"
WINDOW = 15       
EPS = 0.01     


def transition_matrix(seq):
    """P[a][b] = (number of transitions a->b) / (number of appearances of a as a 'from' letter)."""
    counts = {a: {b: 0 for b in ALPHABET} for a in ALPHABET}
    for x, y in zip(seq, seq[1:]):
        counts[x][y] += 1

    P = {a: {b: 0.0 for b in ALPHABET} for a in ALPHABET}
    for a in ALPHABET:
        total = sum(counts[a].values())
        for b in ALPHABET:
            P[a][b] = counts[a][b] / total if total > 0 else 0.0
    return counts, P


def frd_matrix(P1, P2, eps=EPS):
    """FRD[a][b] = log2(P1[a][b] / P2[a][b]); zero probabilities are replaced by eps."""
    M = {a: {} for a in ALPHABET}
    for a in ALPHABET:
        for b in ALPHABET:
            p1 = P1[a][b] if P1[a][b] > 0 else eps
            p2 = P2[a][b] if P2[a][b] > 0 else eps
            M[a][b] = math.log2(p1 / p2)
    return M


def window_score(window, M):
    """w = sum of FRD values for every transition inside the window."""
    return sum(M[x][y] for x, y in zip(window, window[1:]))


def print_matrix(name, M, fmt="{:8.3f}"):
    print(f"\n{name}")
    print("      " + "".join(f"{b:>8}" for b in ALPHABET))
    for a in ALPHABET:
        print(f"{a:>5} " + "".join(fmt.format(M[a][b]) for b in ALPHABET))


def main():
    c1, P1 = transition_matrix(S1)
    c2, P2 = transition_matrix(S2)
    print_matrix("Transition counts S1", c1, "{:8d}")
    print_matrix("Transition matrix S1", P1)
    print_matrix("Transition counts S2", c2, "{:8d}")
    print_matrix("Transition matrix S2", P2)

    M = frd_matrix(P1, P2)
    print_matrix("FRD = log2(P1 / P2)", M)

    positions, scores = [], []
    print(f"\nSliding window (length {WINDOW}) over T:")
    for i in range(len(T) - WINDOW + 1):
        win = T[i:i + WINDOW]
        w = window_score(win, M)
        positions.append(i)
        scores.append(w)
        print(f"  pos {i:2d}  {win}  w = {w:8.3f}")

    plt.figure(figsize=(10, 4))
    plt.plot(positions, scores, marker="o")
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.xticks(positions, [T[i:i + WINDOW] for i in positions], rotation=60, fontsize=8)
    plt.xlabel("Window (start position)")
    plt.ylabel("w")
    plt.title(f"Sliding-window score over T (window = {WINDOW}); w > 0 → more like S1, w < 0 → more like S2")
    plt.tight_layout()
    plt.savefig("window_scores.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
