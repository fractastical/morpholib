import Std

/- A synchronous one-hop line. A transaction in actors.py may take many hops. -/
namespace Locality
variable {α : Type}
abbrev Rule (α : Type) := Int → α → α → α → α

def evolve (f : Rule α) (s : Int → α) : Nat → Int → α
  | 0, i => s i
  | t+1, i => f i (evolve f s t (i-1)) (evolve f s t i) (evolve f s t (i+1))

theorem locality (f : Rule α) (s u : Int → α) (i : Int)
    (l : s (i-1) = u (i-1)) (c : s i = u i) (r : s (i+1) = u (i+1)) :
    evolve f s 1 i = evolve f u 1 i := by simp [evolve,l,c,r]

theorem finitePropagation (f : Rule α) (s u : Int → α) (t : Nat) (i : Int)
    (same : ∀ j, i - (t:Int) ≤ j → j ≤ i + (t:Int) → s j = u j) :
    evolve f s t i = evolve f u t i := by
  induction t generalizing i with
  | zero => exact same i (by omega) (by omega)
  | succ t ih =>
    simp only [evolve]
    congr 1 <;> apply ih <;> intro j h k <;> apply same <;> omega

-- If the left bank ignores its missing right port, right-bank changes never enter.
theorem cutIsolation (f : Rule α) (s u : Int → α) (b : Int)
    (closed : ∀ l c r q, f b l c r = f b l c q)
    (same : ∀ i, i ≤ b → s i = u i) (t : Nat) (i : Int) (hi : i ≤ b) :
    evolve f s t i = evolve f u t i := by
  induction t generalizing i with
  | zero => exact same i hi
  | succ t ih =>
    simp only [evolve]
    rw [ih (i-1) (by omega), ih i hi]
    by_cases h : i = b
    · subst i; apply closed
    · rw [ih (i+1) (by omega)]

inductive Steps : List α → List α → Prop where
  | stop (xs) : Steps xs xs
  | swap (p : List α) (a b : α) (s ys : List α) :
      Steps (p ++ b :: a :: s) ys → Steps (p ++ a :: b :: s) ys

theorem conservation {xs ys : List α} (h : Steps xs ys) : xs.Perm ys := by
  induction h with
  | stop xs => exact List.Perm.refl xs
  | swap p a b s ys _ ih => exact ((List.Perm.swap b a s).append_left p).trans ih

def below (a : Nat) : List Nat → Nat
  | [] => 0
  | b :: bs => (if a > b then 1 else 0) + below a bs

def inv : List Nat → Nat
  | [] => 0
  | a :: xs => below a xs + inv xs

theorem belowSwap (x a b : Nat) (p s : List Nat) :
    below x (p ++ a :: b :: s) = below x (p ++ b :: a :: s) := by
  induction p with
  | nil => simp only [List.nil_append, below]; omega
  | cons y ys ih => simp only [List.cons_append, below, ih]

theorem descent (p s : List Nat) (a b : Nat) (h : a > b) :
    inv (p ++ a :: b :: s) = inv (p ++ b :: a :: s) + 1 := by
  induction p with
  | nil =>
    have h' : ¬ b > a := by omega
    simp only [List.nil_append, inv, below, if_pos h, if_neg h']; omega
  | cons x xs ih =>
    simp only [List.cons_append, inv]
    rw [belowSwap x a b xs s, ih]; omega

#print axioms locality
#print axioms finitePropagation
#print axioms cutIsolation
#print axioms conservation
#print axioms descent
end Locality
