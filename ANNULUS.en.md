# Unrolling the ring: a short proof of the crossing bound

**The Reversed Pinavia configuration** · [中文版](./ANNULUS.md) · [Technical brief (Chinese)](./TECHNICAL-BRIEF.md) · [Inversion proof (Chinese)](./OPTIMALITY.md) · [Research notes (Chinese)](./RESEARCH-NOTES.md)

How few times can the paths through a roundabout cross if every movement has its own lane? For the planar model below, the minimum over all lane orders on an $n$-arm ring is

$$
C_{\min}(n) = n\sum_{j=1}^{n-2}j^2.
$$

The key observation is simple. Unroll the ring into a strip. If the endpoints of two paths occur along the same edge in the order **A enters, B enters, A exits, B exits**, the paths must cross. Counting these alternating endpoints gives the bound without enumerating lane orders.

## A five-arm example

Number the arms clockwise from 0 to 4. One segment joins two adjacent arms. Path A enters at arm 0 and travels three segments to arm 3. Path B travels two segments. Where can B start so that the endpoints alternate?

| B enters at | B exits at | Do the endpoints alternate? |
| ---: | ---: | --- |
| 1 | 3 | No. Both paths exit at arm 3. The shorter path B has its exit endpoint before A's. |
| 2 | 4 | Yes. B enters before A exits and leaves after A exits. |
| 3 | 5 | Yes. At arm 3 the entry endpoints come before the exit endpoints. |

Arm 5 is the next copy of arm 0 on the strip. For lengths 3 and 2, exactly two starting positions work. Repeating the count for all lengths gives the following table. A enters first.

| Length of A | B travels 1 segment | B travels 2 segments | B travels 3 segments |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 |
| 2 | 1 | 2 | 2 |
| 3 | 1 | 2 | 3 |

The entries sum to 14. A can start at any of five arms, so the ring has at least $5\times14=70$ crossings. We count each crossing under **A's starting arm**, even if it occurs elsewhere.

## Model and proof

Let $n\ge 3$ and $m=n-2$. Right turns to the adjacent arm use an outer bypass and are excluded from the count. There are no U-turns. At each arm, one path enters the ring for each clockwise trip length $1,\ldots,m$. Each path occupies a dedicated lane on every segment it traverses. Lane order may vary from segment to segment.

Reading clockwise along the outer boundary, each arm has **entries from longest trip to shortest, followed by exits from shortest trip to longest**. We count pairwise crossings with multiplicity. If two paths cross at two arms, they contribute two crossings.

Cut the annulus open and repeat it indefinitely in both directions. Choose A's starting arm in one fixed copy of the ring and shift the numbering so that A starts at 0. Let A travel $a$ segments. Let B enter at offset $k$ and travel $b$ segments.

1. B must start between A's endpoints, so $1\le k\le a$. Paths starting at the same arm are nested because the longer one enters first. The case $k=a$ counts because entries precede exits at that arm.
2. B must end after A, so $k+b>a$. If $k+b=a$, B is shorter and its exit endpoint comes first.

Thus the possible integer offsets satisfy $\max(0,a-b)<k\le a$. There are exactly $\min(a,b)$ of them. Each forces at least one crossing. Summing over both trip lengths and all starting arms gives

$$
C \ge n\sum_{a=1}^{m}\sum_{b=1}^{m}\min(a,b)
= n\sum_{j=1}^{m}(m-j+1)^2
= \frac{n(n-2)(n-1)(2n-3)}{6}.
$$

To see the middle equality, imagine a stack of $\min(a,b)$ blocks in each cell of the table. Layer $j$ contains precisely the cells with $a,b\ge j$, a square of side $m-j+1$.

**Why is there no factor of one half?** For each alternating pair on the strip, we count from the earlier entry only. Restricting that entry to one period removes duplicates from translating both paths together. Different *relative* translations can force distinct crossings of the same two paths on the ring. In the five-arm example, 10 pairs must cross twice and 50 pairs once, giving $10\times2+50=70$.

## How the construction attains the bound

On each segment, order the lanes **from outside to inside by increasing number of segments remaining**. Break ties by increasing total trip length.

![One arm of the five-arm ring. Three entering paths cross 3, 5 and 6 upstream paths respectively.](./b-Picture/five-arm.en.svg)

*Read the ring from right to left. Blue paths enter from below. Orange paths arrive from the right and either exit or continue. Dashed gray paths belong to the bypass. The three blue paths together make $3+5+6=14$ crossings.*

Paths already on the ring keep their relative order as they exit or continue. At B's entry, A has $a-k$ segments left. B crosses A exactly when $b>a-k$. If they have the same distance left, B has the shorter total trip and takes the outer lane. Thus every crossing corresponds to an alternating pair counted above.

Draw each junction as a disk, connect its endpoints by straight chords, and join consecutive disks by parallel lanes in the prescribed order. Two chords cross at most once per junction. This realizes all the pairwise lower bounds simultaneously and gives the same count as the [discrete model](./OPTIMALITY.md).

Repeating this layout at every arm gives exactly the average of the global lower bound at each arm. This also minimizes the largest crossing count among the arms, since the maximum is at least the average. Section 4 of the [mathematical appendix](./OPTIMALITY.md) discusses uniqueness under a fixed signal grouping.

## Relation to the literature

Baur and Marsh give the minimum geometric intersection number of **two arcs** in an annulus in [*A geometric model of tube categories*, Proposition 3.5 and Corollary 3.6](https://arxiv.org/pdf/1011.0743#page=9). On the strip, fix one lift of the first arc and count alternating endpoints over all whole-period translates of the second. This accounts for relative translations without double counting.

Here the boundary order, trip lengths and summation range come from the lane model. The lane order above shows that a single layout attains the minimum for every pair at once.

## Independent checks

The Python function `annulus_check` in [verify_roundabout.py](./verify_roundabout.py) numbers the $2m$ boundary endpoints at each arm in order. The period is $2mn$. A path starting at arm $i$ and traveling $d$ segments has endpoints

$$
(2mi+m-d,\quad 2m(i+d)+m+d-1).
$$

For each pair of arcs, the program counts the translates of the longer arc's endpoints that lie strictly between the shorter arc's endpoints. It compares this count with the offset calculation and the actual lane layout for $3\le n\le25$. Run `python verify_roundabout.py` from the repository root.

In the [Lean 4 source](./formal/Roundabout.lean), `offsetCount` verifies the number of admissible offsets and `minSum` verifies the double-sum identity. The geometric argument above is a paper proof. The Lean proof of global optimality uses a separate inversion argument.
