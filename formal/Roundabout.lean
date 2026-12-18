import Init

/-
  Clockwise roundabout. Each stream is labelled (remaining segments, total length).
  Only ordinary finite sums and the Lean standard library are used.
-/
namespace Roundabout

-- Sum over 0, ..., n-1.
def s : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n+1, f => s n f + f n

variable {n : Nat} {f g : Nat → Nat}

theorem sCong (h : ∀ i, i < n → f i = g i) : s n f = s n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [s, s, ih (fun i hi => h i (by omega)), h n (by omega)]

@[simp] theorem sZero (n : Nat) : s n (fun _ => 0) = 0 := by
  induction n <;> simp_all [s]

theorem sAdd (n : Nat) (f g : Nat → Nat) :
    s n (fun i => f i + g i) = s n f + s n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [s, ih]; omega

theorem sHead (n : Nat) (f : Nat → Nat) :
    s (n+1) f = f 0 + s n (fun i => f (i+1)) := by
  induction n with
  | zero => simp [s]
  | succ n ih => rw [s, ih, s]; omega

theorem sSwap (a b : Nat) (F : Nat → Nat → Nat) :
    s a (fun i => s b (F i)) = s b (fun j => s a (fun i => F i j)) := by
  induction a with
  | zero => simp [s]
  | succ a ih => simp only [s, ih, sAdd]

theorem sCut (a t k : Nat) :
    s a (fun i => if t ≤ i then k else 0) = (a-t)*k := by
  induction a with
  | zero => simp [s]
  | succ a ih =>
    rw [s, ih]
    by_cases h : t ≤ a
    · rw [if_pos h, show a+1-t = a-t+1 by omega, Nat.succ_mul]
    · rw [if_neg h, show a+1-t = 0 by omega, show a-t = 0 by omega, Nat.add_zero]

theorem sExtend (a b : Nat) (h : a ≤ b) (f : Nat → Nat) :
    s a f = s b (fun i => if i < a then f i else 0) := by
  induction b with
  | zero => have : a = 0 := by omega
            subst a; rfl
  | succ b ih =>
    by_cases e : a = b+1
    · subst a; apply sCong; intro i hi; simp [hi]
    · simp only [s, if_neg (by omega : ¬ b < a), Nat.add_zero, ih (by omega)]

def squares (m : Nat) := s m (fun j => (j+1)*(j+1))

theorem revSquares (m : Nat) :
    s m (fun t => (m-t)*(m-t)) = squares m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [sHead, Nat.sub_zero]
    simp only [Nat.succ_sub_succ_eq_sub, ih, squares, s]
    omega

theorem closedForm (m : Nat) :
    6 * squares m = m * (m+1) * (2*m+1) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [show squares (m+1) = squares m + (m+1)*(m+1) by rfl, Nat.mul_add, ih]
    simp only [Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.mul_one, Nat.mul_assoc,
      Nat.mul_comm, Nat.mul_left_comm]
    rw [show m * (m * 6) = m*m * 6 by rw [Nat.mul_assoc],
        show m * (m * 2) = m*m * 2 by rw [Nat.mul_assoc]]
    omega

/-- Sum the mixed pairs t < d, t < p, with 1 ≤ d,p ≤ m. -/
theorem mixed (m : Nat) :
    s m (fun i => s (i+1) (fun t => s m (fun j => if t ≤ j then 1 else 0))) =
    squares m := by
  simp only [sCut, Nat.mul_one]
  calc
    _ = s m (fun i => s m (fun t => if t < i+1 then m-t else 0)) := by
      apply sCong; intro i hi; exact sExtend _ _ hi _
    _ = s m (fun t => s m (fun i => if t ≤ i then m-t else 0)) := by
      rw [sSwap]; simp only [Nat.lt_succ_iff]
    _ = _ := by simp only [sCut, revSquares]

theorem sConst (n k : Nat) : s n (fun _ => k) = n*k := by
  induction n with
  | zero => simp [s]
  | succ n ih => rw [s, ih, Nat.succ_mul]

-- In the unfolded annulus the second route starts k stations later.
-- The endpoints alternate exactly for 1 ≤ k ≤ a and a < k+b.
theorem offsetCount (a b : Nat) :
    s a (fun i => if a < (i+1)+b then 1 else 0) = min a b := by
  have h : s a (fun i => if a < (i+1)+b then 1 else 0) =
           s a (fun i => if a-b ≤ i then 1 else 0) := by
    apply sCong; intro i _
    simp only [show a < (i+1)+b ↔ a-b ≤ i by omega]
  rw [h, sCut, Nat.mul_one]; omega

theorem minSum (m : Nat) :
    s m (fun i => s m (fun j => min (i+1) (j+1))) = squares m := by
  rw [← mixed]
  apply sCong; intro i _
  rw [sSwap (i+1) m]
  apply sCong; intro j _
  have h := sExtend (min (i+1) (j+1)) (i+1) (by omega) (fun _ => 1)
  rw [sConst] at h
  rw [Nat.mul_one] at h
  rw [h]
  apply sCong; intro t ht
  simp only [show t < min (i+1) (j+1) ↔ t ≤ j by omega]

abbrev Lane := Nat × Nat
-- On lexicographically increasing pairs, true means the pair is reversed.
-- The lower bound holds even for arbitrary bits, hence for every permutation.
abbrev OrderBits := Lane → Lane → Bool
def earlier (a b : Lane) : Bool :=
  decide (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2))
def up (x : Lane) : Lane := (x.1+1,x.2)
def standard : OrderBits := fun _ _ => false

-- Ports have 0 ≤ r ≤ d, segments 1 ≤ r ≤ d. All have 1 ≤ d ≤ m.
def ports (m : Nat) (f : Lane → Nat) :=
  s m (fun i => s (i+2) (fun t => f (t,i+1)))
def old (m : Nat) (f : Lane → Nat) :=
  s m (fun i => s (i+1) (fun t => f (t,i+1)))
def arriving (m : Nat) (f : Lane → Nat) :=
  s m (fun i => f (i+1,i+1))
def leaving (m : Nat) (f : Lane → Nat) :=
  s m (fun i => f (0,i+1))

theorem byInput (m : Nat) (f : Lane → Nat) :
    ports m f = old m f + arriving m f := by
  unfold ports old arriving
  rw [← sAdd]; rfl

theorem byOutput (m : Nat) (f : Lane → Nat) :
    ports m f = leaving m f + old m (fun x => f (up x)) := by
  unfold ports old leaving
  rw [← sAdd]
  apply sCong; intro i _
  exact sHead (i+1) (fun t => f (t,i+1))

theorem oldCong {m : Nat} {f g : Lane → Nat}
    (h : ∀ x : Lane, x.1 < x.2 → f x = g x) : old m f = old m g := by
  apply sCong; intro i _
  apply sCong; intro t ht
  exact h (t,i+1) ht

theorem arrCong {m : Nat} {f g : Lane → Nat}
    (h : ∀ i, f (i+1,i+1) = g (i+1,i+1)) : arriving m f = arriving m g := by
  apply sCong; intro i _
  exact h i

theorem oldAdd (m : Nat) (f g : Lane → Nat) :
    old m (fun x => f x + g x) = old m f + old m g := by
  simp only [old, sAdd]

@[simp] theorem earlierUp (x y : Lane) : earlier (up x) (up y) = earlier x y := by
  simp [earlier, up]

-- Reversal indicators, queried only when a < b in the reference order.
-- A precedes C on input. B precedes D on output.
def input (P : OrderBits) (a b : Lane) : Bool :=
  if a.1 = a.2 then false
  else if b.1 = b.2 then true
  else P (up a) (up b)

def output (Q : OrderBits) (a b : Lane) : Bool :=
  if a.1 = 0 then false else Q a b

def weight (P : OrderBits) (a b : Lane) : Nat :=
  if earlier a b then (P a b).toNat else 0

def pairs (m : Nat) (F : Lane → Lane → Nat) :=
  ports m (fun a => ports m (F a))
def potential (m : Nat) (P : OrderBits) :=
  old m (fun x => old m (fun y => weight P (up x) (up y)))

theorem inputCount (m : Nat) (P : OrderBits) :
    pairs m (weight (input P)) = potential m P + squares m := by
  unfold pairs
  rw [byInput]
  have fresh : arriving m (fun a => ports m (weight (input P) a)) = 0 := by
    simp [arriving, ports, weight, input]
  rw [fresh, Nat.add_zero]
  unfold potential
  have hm : old m (fun x => s m (fun j => if x.1 ≤ j then 1 else 0)) = squares m :=
    mixed m
  rw [← hm, ← oldAdd]
  apply oldCong; intro a ha
  rw [byInput]
  congr 1
  · apply oldCong; intro b hb
    simp [weight, input, Nat.ne_of_lt ha, Nat.ne_of_lt hb]
  · apply sCong; intro j _
    have eqv : earlier a (j+1,j+1) = decide (a.1 ≤ j) := by
      unfold earlier
      apply decide_eq_decide.mpr
      simp only
      omega
    simp [weight, input, Nat.ne_of_lt ha, eqv]

theorem outputCount (m : Nat) (Q : OrderBits) :
    pairs m (weight (output Q)) = potential m Q := by
  unfold pairs
  rw [byOutput]
  have gone : leaving m (fun a => ports m (weight (output Q) a)) = 0 := by
    simp [leaving, ports, weight, output]
  rw [gone, Nat.zero_add]
  apply oldCong; intro a _
  rw [byOutput]
  have noRev : leaving m (weight (output Q) (up a)) = 0 := by
    simp [leaving, weight, earlier, up]
  rw [noRev, Nat.zero_add]
  rfl

-- One crossing per pair with different endpoint orders. A new inversion
-- is a previously ordered pair whose output order is reversed.
def cross (m : Nat) (P Q : OrderBits) :=
  pairs m (weight (fun a b => xor (input P a b) (output Q a b)))
def created (m : Nat) (P Q : OrderBits) :=
  pairs m (weight (fun a b => !input P a b && output Q a b))

theorem pairsAdd (m : Nat) (f g : Lane → Lane → Nat) :
    pairs m (fun x y => f x y + g x y) = pairs m f + pairs m g := by
  simp only [pairs, ports, sAdd]

theorem localBalance (m : Nat) (P Q : OrderBits) :
    cross m P Q + potential m Q = potential m P + squares m + 2 * created m P Q := by
  rw [← outputCount m Q, ← inputCount m P, Nat.two_mul]
  unfold cross created
  rw [← pairsAdd, ← pairsAdd, ← pairsAdd]
  apply congrArg (pairs m)
  funext a b
  simp only [weight]
  cases earlier a b <;> cases input P a b <;> cases output Q a b <;> rfl

theorem standardCount (m : Nat) : cross m standard standard = squares m := by
  have h := localBalance m standard standard
  have hz : created m standard standard = 0 := by
    simp [created, pairs, ports, weight, output, standard]
  rw [hz] at h
  omega

theorem pathBalance (m n : Nat) (L : Nat → OrderBits) :
    s n (fun i => cross m (L i) (L (i+1))) + potential m (L n) =
    potential m (L 0) + n * squares m + 2 * s n (fun i => created m (L i) (L (i+1))) := by
  induction n with
  | zero => simp [s]
  | succ n ih =>
    have h := localBalance m (L n) (L (n+1))
    simp only [s, Nat.succ_mul, Nat.mul_add]
    omega

-- A layout may choose a different order at every segment. Periodic indexing
-- identifies the last outgoing order with the first incoming order.
def atSeg (m : Nat) (L : Nat → OrderBits) (i : Nat) := L (i % (m+2))
def cost (m : Nat) (L : Nat → OrderBits) (i : Nat) :=
  cross m (atSeg m L i) (atSeg m L (i+1))
def total (m : Nat) (L : Nat → OrderBits) := s (m+2) (cost m L)
def extra (m : Nat) (L : Nat → OrderBits) :=
  s (m+2) (fun i => created m (atSeg m L i) (atSeg m L (i+1)))

theorem ringBalance (m : Nat) (L : Nat → OrderBits) :
    total m L = (m+2) * squares m + 2 * extra m L := by
  have h := pathBalance m (m+2) (atSeg m L)
  have he : atSeg m L (m+2) = atSeg m L 0 := by simp [atSeg]
  rw [he] at h
  unfold total cost extra
  omega

def canonical : Nat → OrderBits := fun _ => standard

theorem canonicalCost (m i : Nat) : cost m canonical i = squares m :=
  standardCount m

theorem optimal (m : Nat) (L : Nat → OrderBits) :
    total m canonical = (m+2) * squares m ∧ total m canonical ≤ total m L := by
  have h : total m canonical = (m+2) * squares m := by
    unfold total; rw [show cost m canonical = (fun _ => squares m) by funext i; exact canonicalCost m i, sConst]
  exact ⟨h, by rw [h, ringBalance]; omega⟩

theorem sumSmall (n k : Nat) (f : Nat → Nat) (h : ∀ i, i < n → f i < k) :
    s n f ≤ n*k := by
  induction n with
  | zero => simp [s]
  | succ n ih =>
    have h₁ := ih (fun i hi => h i (by omega))
    have h₂ := h n (by omega)
    rw [s, Nat.succ_mul]
    omega

theorem minimax (m : Nat) (L : Nat → OrderBits) :
    (∀ i, cost m canonical i = squares m) ∧
    ∃ i, i < m+2 ∧ squares m ≤ cost m L i := by
  refine ⟨canonicalCost m, ?_⟩
  apply Classical.byContradiction
  intro h
  have small : ∀ i, i < m+2 → cost m L i < squares m := by
    intro i hi; exact Nat.lt_of_not_ge (fun ge => h ⟨i, hi, ge⟩)
  have h₁ := sumSmall (m+1) (squares m) (cost m L) (fun i hi => small i (by omega))
  have h₂ := small (m+1) (by omega)
  have h₃ := ringBalance m L
  unfold total at h₃
  rw [s, Nat.succ_mul] at h₃
  omega

-- All streams are present on the same set of valid lanes. Restrict the
-- claims to these labels: values of a bit table elsewhere do not matter.
def port (m : Nat) (x : Lane) : Prop := 1 ≤ x.2 ∧ x.2 ≤ m ∧ x.1 ≤ x.2
def segment (m : Nat) (x : Lane) : Prop := port m x ∧ 1 ≤ x.1
def FixedPhases (m : Nat) (L : Nat → OrderBits) : Prop :=
  ∀ (i : Nat) (a b : Lane), port m a → port m b → earlier a b = true →
    (a.1 = a.2 ↔ b.1 = b.2) →
    input (atSeg m L i) a b = output (atSeg m L (i+1)) a b

theorem twoPhases (m : Nat) : FixedPhases m canonical := by
  intro i a b _ _ _ same
  by_cases h : a.1 = a.2
  · simp [input, output, h, atSeg, canonical, standard]
  · simp [input, output, h, not_congr same |>.mp h, atSeg, canonical, standard]

-- Stream (0,1) exits, stream (1,1) enters. They conflict for every layout.
theorem unavoidable (m : Nat) (hm : 1 ≤ m) (P Q : OrderBits) :
    port m (0,1) ∧ port m (1,1) ∧ earlier (0,1) (1,1) = true ∧
    input P (0,1) (1,1) ≠ output Q (0,1) (1,1) := by
  simp [port, hm, earlier, input, output]

-- Propagate an upstream comparison to the next junction. The first
-- coordinate of the earlier reference label decreases until it exits.
theorem fixedUnique {m : Nat} {L : Nat → OrderBits} (h : FixedPhases m L)
    (i : Nat) (a b : Lane) (ha : segment m a) (hb : segment m b)
    (lt : earlier a b = true) : atSeg m L i a b = false := by
  obtain ⟨r,d⟩ := a
  obtain ⟨t,e⟩ := b
  induction r generalizing t i with
  | zero => simp [segment] at ha
  | succ r ih =>
    cases t with
    | zero => simp [segment] at hb
    | succ t =>
      simp only [segment, port] at ha hb
      have ra : r < d := by omega
      have tb : t < e := by omega
      have le : earlier (r,d) (t,e) = true := by
        simpa [earlier] using lt
      have step := h i (r,d) (t,e) (by simp only [port]; omega)
        (by simp only [port]; omega) le (by simp [Nat.ne_of_lt ra, Nat.ne_of_lt tb])
      simp only [input, if_neg (Nat.ne_of_lt ra), if_neg (Nat.ne_of_lt tb), up, output] at step
      rw [step]
      split
      · rfl
      · simp only [earlier, decide_eq_true_eq] at lt
        exact ih (i+1) (by simp only [segment, port]; omega) t
          (by simp only [segment, port]; omega) le

-- A rank increases from outside to inside. Ranks need not be consecutive.
-- Comparisons on invalid or non-increasing pairs are ignored.
abbrev Ranks := Nat → Lane → Nat
def encode (m : Nat) (R : Ranks) (i : Nat) (a b : Lane) : Bool :=
  decide (1 ≤ a.1 ∧ a.1 ≤ a.2 ∧ a.2 ≤ m ∧
          1 ≤ b.1 ∧ b.1 ≤ b.2 ∧ b.2 ≤ m ∧ earlier a b = true ∧ R i b < R i a)

-- Direct endpoint keys. The first component separates A/C and B/D,
-- and the second is the rank within that block.
def inKey (R : Ranks) (i : Nat) (a : Lane) : Lane :=
  if a.1 = a.2 then (0,a.2) else (1,R i (up a))
def outKey (R : Ranks) (i : Nat) (a : Lane) : Lane :=
  if a.1 = 0 then (0,a.2) else (1,R i a)

theorem endpointOrder {m : Nat} (R : Ranks) (i j : Nat) (a b : Lane)
    (ha : port m a) (hb : port m b) (lt : earlier a b = true) :
    input (encode m R i) a b = earlier (inKey R i b) (inKey R i a) ∧
    output (encode m R j) a b = earlier (outKey R j b) (outKey R j a) := by
  unfold port at ha hb
  simp only [earlier, decide_eq_true_eq] at lt
  constructor
  · by_cases h : a.1 = a.2 <;> by_cases k : b.1 = b.2 <;>
      simp [input, encode, inKey, h, k, earlier, up] <;> try omega
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]; omega
  · by_cases h : a.1 = 0 <;> by_cases k : b.1 = 0 <;>
      simp [output, encode, outKey, h, k, earlier] <;> try omega
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]; omega

def reference (m : Nat) : Ranks := fun _ a => (m+1)*a.1 + a.2

theorem referenceStrict {m : Nat} (i : Nat) (a b : Lane)
    (ha : a.2 ≤ m) (lt : earlier a b = true) :
    reference m i a < reference m i b := by
  simp only [earlier, decide_eq_true_eq] at lt
  unfold reference
  rcases lt with h | ⟨h,h'⟩
  · have bound := Nat.mul_le_mul_left (m+1) (show a.1+1 ≤ b.1 from h)
    rw [Nat.mul_succ] at bound
    omega
  · rw [h]; omega

theorem encodeReference (m : Nat) : encode m (reference m) = canonical := by
  funext i a b
  simp only [encode, canonical, standard, decide_eq_false_iff_not]
  rintro ⟨_,_,ha,_,_,_,lt,h⟩
  exact Nat.lt_asymm (referenceStrict i a b ha lt) h

theorem rankedOptimal (m : Nat) (R : Ranks) :
    total m (encode m (reference m)) = (m+2) * squares m ∧
    total m (encode m (reference m)) ≤ total m (encode m R) ∧
    (∀ i, cost m (encode m (reference m)) i = squares m) ∧
    (∃ i, i < m+2 ∧ squares m ≤ cost m (encode m R) i) ∧
    FixedPhases m (encode m (reference m)) := by
  rw [encodeReference]
  exact ⟨(optimal m (encode m R)).1, (optimal m (encode m R)).2, canonicalCost m,
    (minimax m (encode m R)).2, twoPhases m⟩

def Distinct (m : Nat) (R : Ranks) : Prop :=
  ∀ i, i < m+2 → ∀ a b, segment m a → segment m b → a ≠ b → R i a ≠ R i b

theorem referenceDistinct (m : Nat) : Distinct m (reference m) := by
  intro i _ a b ha hb ne
  have casesAB : earlier a b = true ∨ earlier b a = true := by
    simp only [earlier, decide_eq_true_eq]
    have : a.1 ≠ b.1 ∨ a.2 ≠ b.2 := by
      apply Classical.byContradiction
      intro h
      exact ne (Prod.ext (by omega) (by omega))
    omega
  rcases casesAB with h | h
  · exact Nat.ne_of_lt (referenceStrict i a b ha.1.2.1 h)
  · exact Nat.ne_of_gt (referenceStrict i b a hb.1.2.1 h)

theorem rankedUnique {m : Nat} {R : Ranks} (distinct : Distinct m R)
    (h : FixedPhases m (encode m R)) (i : Nat) (hi : i < m+2)
    (a b : Lane) (ha : segment m a) (hb : segment m b)
    (lt : earlier a b = true) : R i a < R i b := by
  have ne : a ≠ b := by
    intro e; subst b; simp [earlier] at lt
  have hn := distinct i hi a b ha hb ne
  have rev := fixedUnique h i a b ha hb lt
  simp only [atSeg, Nat.mod_eq_of_lt hi, encode, decide_eq_false_iff_not] at rev
  have nlt : ¬ R i b < R i a := fun bad =>
    rev ⟨ha.2, ha.1.2.2, ha.1.2.1, hb.2, hb.1.2.2, hb.1.2.1, lt, bad⟩
  omega

-- Evaluate the endpoint definition itself, independently of the general proof.
example : cross 3 standard standard = 14 := by decide
example : total 3 canonical = 70 := by decide

end Roundabout

#print axioms Roundabout.offsetCount
#print axioms Roundabout.minSum
#print axioms Roundabout.endpointOrder
#print axioms Roundabout.referenceDistinct
#print axioms Roundabout.rankedOptimal
#print axioms Roundabout.rankedUnique
#print axioms Roundabout.closedForm
#print axioms Roundabout.ringBalance
#print axioms Roundabout.optimal
#print axioms Roundabout.minimax
#print axioms Roundabout.twoPhases
#print axioms Roundabout.unavoidable
#print axioms Roundabout.fixedUnique
